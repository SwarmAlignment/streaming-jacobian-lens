#!/usr/bin/env python3
"""glm53_backward.py -- the layer-streamed Jacobian-lens backward for GLM-5.3 (jlens estimator, one layer at a time).

jlens.fitting.jacobian_for_prompt keeps ONE autograd graph over every layer and runs ceil(d/dim_batch)
backward passes through it. GLM-5.3 cannot be resident, so this module computes the same estimator
reorganised by layer:

  forward (batch 1): run every layer once, store its INPUT residual h_k and the discrete choices it made
                     (the DSA top-k key indices its attention used, and the router's top-8 experts per token);
  backward:          carry the cotangent block G[r, p, :] for ALL output rows r = 0..d-1 at once
                     (G at the target = one-hot e_r at every valid target position, exactly jlens' cotangent),
                     and walk the layers in reverse. For layer k: recompute its forward from the stored h_k on
                     the prompt replicated dim_batch times (activation recompute) with the stored DSA indices
                     and expert choices PINNED, then push G through the layer's VJP dim_batch rows at a time
                     (retain_graph across chunks, like jlens). G is then the cotangent at h_k = output of layer
                     k-1, and  J_{k-1}[r, :] = mean over valid source positions p of G[r, p, :]   (jlens' rows).

Linearity: VJPs are linear and every row r is independent, so walking all rows through layer k before
layer k-1 gives the same numbers as jlens' walking a dim_batch block through all layers (checked against stock
jacobian_for_prompt on a tiny random GlmMoeDsa model; that check script is not part of this release).

What is held fixed (not differentiated), and why:
  * DSA key selection (the indexer's top-k): transformers runs the indexer under @torch.no_grad, so stock jlens
    holds it fixed too (the paper's frozen-QK variant, for the selection only). At S <= index_topk (2048) the
    selection is every key and attention is exactly dense causal MLA, so nothing is lost at 128 tokens.
  * Expert choice (router top-8): discrete, so piecewise constant; the gradient flows through the chosen
    experts and through their gate weights (sigmoid scores, renormalised, x2.5), exactly as autograd does in
    stock jlens. PINNING the choice to the batch-1 forward's makes the Jacobian be taken at exactly the
    routing the stored forward used, independent of dim_batch (bf16 kernels at batch B can otherwise flip a
    near-tie expert; the streamed-forward check found 8th/9th margins of 1e-5). The number of slots the free
    batch-B router would have chosen differently is recorded.

Precision: weights bf16 (dequantised FP8). The layer's two branches (attention, MLP) are differentiated in
bf16 like stock jlens; the carried cotangent and the two residual-skip additions are kept in `carry_dtype`
(fp32 by default; jlens with a bf16 model rounds them to bf16 at every layer).
"""
from __future__ import annotations

import contextlib
import time

import torch
import torch.nn.functional as F

SKIP_FIRST_N_POSITIONS = 16  # jlens.fitting.SKIP_FIRST_N_POSITIONS


def valid_positions(S: int, skip_first: int = SKIP_FIRST_N_POSITIONS) -> torch.Tensor:
    """jlens.fitting.valid_position_mask as indices: skip_first .. S-2."""
    if S <= skip_first + 1:
        raise ValueError(f"prompt too short: S={S}, need > {skip_first + 1}")
    return torch.arange(skip_first, S - 1)


# ---------------------------------------------------------------------------------------------- routing pin
def _is_moe(layer) -> bool:
    return hasattr(layer.mlp, "gate")


@contextlib.contextmanager
def pin_choices(layer, dsa_idx: torch.Tensor | None, router_idx: torch.Tensor | None, B: int, stats: dict):
    """Within the block, `layer` uses the stored discrete choices for a batch of B replicas:
    attention uses dsa_idx ([1,S,k] int32) as its key selection (full-indexer layers have their indexer
    detached for the duration and get it via prev_topk_indices, which is the path shared layers take anyway),
    and the MoE router uses router_idx ([S,top_k]) as its expert choice while its weights stay differentiable.
    stats['router_free_mismatch_slots'] counts slots where the router's own top-k (at batch B) disagrees."""
    attn = layer.self_attn
    saved_indexer = attn.indexer
    gate = layer.mlp.gate if _is_moe(layer) else None
    saved_fwd = None
    if gate is not None and router_idx is not None:
        if gate.num_group != 1 or gate.topk_group != 1:
            raise NotImplementedError("pinned routing assumes n_group == topk_group == 1 (GLM-5.3)")
        saved_fwd = gate.forward
        idx_rep = router_idx.long().repeat(B, 1)  # rows are b*S + s, matching hidden.view(-1, H)

        def pinned(hidden_states):
            hs = hidden_states.view(-1, gate.hidden_dim)
            ct = torch.float64 if hs.dtype == torch.float64 else torch.float32  # fp32 as transformers; fp64 for checks
            logits = F.linear(hs.type(ct), gate.weight.type(ct))
            scores = logits.sigmoid()
            idx = idx_rep[: hs.shape[0]]
            with torch.no_grad():  # n_group == topk_group == 1 for GLM-5.3, so plain top-k is the router's choice
                free = torch.topk(scores + gate.e_score_correction_bias, k=gate.top_k, dim=-1, sorted=False)[1]
                common = (free[:, :, None] == idx[:, None, :]).any(-1).sum(-1)
                stats["router_free_mismatch_slots"] = stats.get("router_free_mismatch_slots", 0) + int(
                    (gate.top_k - common).sum())
                stats["router_slots"] = stats.get("router_slots", 0) + int(idx.numel())
            w = scores.gather(1, idx)
            if gate.norm_topk_prob:
                w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
            w = w * gate.routed_scaling_factor
            return logits, w, idx

        gate.forward = pinned
    try:
        if dsa_idx is not None:
            attn.indexer = None
        yield (dsa_idx.expand(B, -1, -1) if dsa_idx is not None else None)
    finally:
        attn.indexer = saved_indexer
        if saved_fwd is not None:
            gate.forward = saved_fwd


# ---------------------------------------------------------------------------------------------- forward pieces
def layer_forward_capture(layer, h, ctx, prev_topk=None):
    """layer.forward on h [1,S,H] (no grad) that also returns the discrete choices it made:
    (out, dsa_idx_used [1,S,k] int32, router_idx [S,top_k] or None). `ctx` = dict(mask, pe, pos)."""
    got = {}
    hnd = None
    if _is_moe(layer):
        hnd = layer.mlp.gate.register_forward_hook(lambda m, i, o: got.__setitem__("r", o[2].detach().clone()))
    try:
        with torch.no_grad():
            out, topk = layer(h, attention_mask=ctx["mask"], position_embeddings=ctx["pe"], position_ids=ctx["pos"],
                              past_key_values=None, use_cache=False, prev_topk_indices=prev_topk)
    finally:
        if hnd is not None:
            hnd.remove()
    return out, topk, got.get("r")


def _attn_branch(layer, h, ctx, dsa_rep):
    a, _, _ = layer.self_attn(hidden_states=layer.input_layernorm(h), attention_mask=ctx["mask"],
                              position_ids=ctx["pos"], past_key_values=None, use_cache=False,
                              position_embeddings=ctx["pe"], prev_topk_indices=dsa_rep)
    return a


def _mlp_branch(layer, x1):
    return layer.mlp(layer.post_attention_layernorm(x1))


def layer_forward_split(layer, h, ctx, dsa_rep):
    """The decoder layer written as its two residual branches (same ops, same order as
    GlmMoeDsaDecoderLayer.forward): x1 = h + attn(norm(h)); out = x1 + mlp(norm(x1))."""
    x1 = h + _attn_branch(layer, h, ctx, dsa_rep)
    return x1 + _mlp_branch(layer, x1)


# ---------------------------------------------------------------------------------------------- the VJP sweep
class LayerVJP:
    """Recompute layer k's forward on h_in replicated B times (choices pinned) and keep two retained graphs:
    A: h -> attn branch a;  M: x1 -> mlp branch m  (x1 = h + a, a leaf of its own).
    vjp(g) for g [b<=B, S, H] in carry dtype returns the cotangent at h, in carry dtype:
        g_x1 = g + (dm/dx1)^T g ;  g_h = g_x1 + (da/dh)^T g_x1."""

    def __init__(self, layer, h_in, ctx, dsa_idx, router_idx, B: int):
        self.layer, self.B = layer, B
        self.stats: dict = {}
        self._pin = pin_choices(layer, dsa_idx, router_idx, B, self.stats)
        dsa_rep = self._pin.__enter__()
        try:
            with torch.enable_grad():
                self.h = h_in.expand(B, -1, -1).detach().clone().requires_grad_(True)
                self.a = _attn_branch(layer, self.h, ctx, dsa_rep)
                x1 = (self.h.detach() + self.a.detach())
                self.x1 = x1.requires_grad_(True)
                self.m = _mlp_branch(layer, self.x1)
        finally:
            self._pin.__exit__(None, None, None)
        self.dtype = self.a.dtype

    def vjp(self, g: torch.Tensor, last: bool = False) -> torch.Tensor:
        b = g.shape[0]
        B = self.B

        def pad(x):
            x = x.to(self.dtype)
            if b == B:
                return x
            return torch.cat([x, x.new_zeros((B - b,) + tuple(x.shape[1:]))], 0)

        gm = torch.autograd.grad(self.m, self.x1, grad_outputs=pad(g), retain_graph=True)[0][:b]
        g_x1 = g + gm.to(g.dtype)
        del gm
        ga = torch.autograd.grad(self.a, self.h, grad_outputs=pad(g_x1), retain_graph=not last)[0][:b]
        return g_x1 + ga.to(g.dtype)

    def close(self):
        self.h = self.a = self.x1 = self.m = None


def init_cotangent(n_rows: int, S: int, H: int, valid: torch.Tensor, device, dtype=torch.float32,
                   row0: int = 0) -> torch.Tensor:
    """jlens' cotangent for output rows row0..row0+n_rows-1: G[r, p, row0 + r] = 1 at every valid target p."""
    G = torch.zeros((n_rows, S, H), dtype=dtype, device=device)
    r = torch.arange(n_rows, device=device)
    G[r[:, None], valid.to(device)[None, :], (row0 + r)[:, None]] = 1.0
    return G


def sweep_layer(layer, h_in, ctx, dsa_idx, router_idx, G: torch.Tensor, B: int, *, sync_timing=True) -> dict:
    """In place: G [R, S, H] (cotangent at layer k's OUTPUT for R rows) becomes the cotangent at its INPUT."""
    t0 = time.perf_counter()
    vj = LayerVJP(layer, h_in, ctx, dsa_idx, router_idx, B)
    if sync_timing:
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    R = G.shape[0]
    starts = list(range(0, R, B))
    for i, s in enumerate(starts):
        e = min(s + B, R)
        G[s:e] = vj.vjp(G[s:e], last=(i == len(starts) - 1))
    if sync_timing:
        torch.cuda.synchronize()
    t2 = time.perf_counter()
    st = dict(vj.stats)
    vj.close()
    st.update({"recompute_s": t1 - t0, "vjp_s": t2 - t1, "n_chunks": len(starts)})
    return st


def jlens_rows(G: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[R, H] fp32: mean over valid source positions (jacobian_for_prompt's `rows`)."""
    return G[:, valid.to(G.device), :].float().mean(dim=1)
