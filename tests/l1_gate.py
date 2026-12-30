#!/usr/bin/env python3
"""l1_gate.py -- Kimi-K3 lens gate L1: on a TINY random Kimi, the STREAMED lens estimator must equal full torch
autograd, for every layer, for the prefix and for each block of the attention-residual state, in float32.

The lens (the residual-state definition in the README): the state entering layer l is S_l = (prefix p_l [T,d],
blocks b_l[m] [T,d]); the output is y = _apply_output_attn_res(p_last, blocks_last) (before the final norm). For every output coordinate i, the cotangent
is e_i at EVERY target position (summed over targets), and the gradient on each state vector is AVERAGED over source
positions: J_prefix_l[i, :] and J_block_l[m][i, :]. The lens is J_l = J_prefix_l + sum_m J_block_l[m] (the uniform shift
of the whole state); the per-block terms are kept. Same estimator as GLM-5.3's (jlens: rows summed over targets,
averaged over sources), on a state instead of one residual.

REFERENCE: batch 1, the whole chain in one autograd graph, retain_grad on every layer's input state, one backward per
output coordinate. Routed experts run the PLAIN path (dequantised MXFP4 weights through F.linear).
STREAMED (what the real-model run, kimi_k3/l2_one_prompt.py, does): forward with no graph, storing each layer's
input state; then from the top, each layer recomputed from its stored state with the cotangent rows batched through the batch dimension (h [R,T,d], blocks
[R*T,nb,d]) in chunks of R, vjp, carry the cotangent down. Routed experts run kimi_stream's ExpertLinear (re-unpacks
MXFP4 in backward), so this also checks that custom backward.
Tiny model: l1_tiny_probe.tiny_config (d 64, 7 layers: KDA x5, MLA x2, block size 2), every MoE layer bound to
kimi_stream.moe_forward with random MXFP4 experts (8 experts, 2 per token). Seed 20261018, T 9.
PASS: for every layer, prefix and each block, and the summed lens: max|stream - ref| <= tol * max|ref|, with tol 1e-6
at R = 1 (must be exact) and 1e-3 for batched R (the KDA kernels' batch-shape numerics). Chunk sizes from KIMI_L1_RS
(default "16,64"; "1,16,64" includes the exact R = 1 check). Prints one JSON object; exit 0 PASS, 1 FAIL, 2 error.
Options (environment): KIMI_L1_PIN=1 pins MoE routing to the batch-1 forward's choice; KIMI_L1_WCACHE=1 uses the
unpack-once expert cache; KIMI_L1_ALL_MLA=1 makes every layer eager MLA (no flash-linear-attention kernels).
Needs a CUDA GPU, KIMI_K3_CKPT (only the snapshot's config and modelling code are read, no weights) and
flash-linear-attention:  KIMI_K3_CKPT=/path/to/Kimi-K3 KIMI_L1_RS=1,16,64 python tests/l1_gate.py
"""
import json
import os
import sys
import traceback
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root
from kimi_k3 import kimi_stream as K  # noqa: E402
from l1_tiny_probe import tiny_config  # noqa: E402

TOL = 1e-4                 # superseded by the reviewed rule below; kept as history
TOL_EXACT, TOL_BATCHED = 1e-6, 1e-3   # R=1 must be exact; batched R carries the KDA kernels' batch-shape numerics
T = 9


def random_mxfp4(E, out, inn, gen, dev):
    """[E,out,inn/2] U8 nibble pairs and [E,out,inn/32] E8M0 scales (2^-3 .. 2^-1: modest weights)."""
    packed = torch.randint(0, 256, (E, out, inn // 2), generator=gen, dtype=torch.uint8).to(dev)
    scale = torch.randint(124, 127, (E, out, inn // 32), generator=gen, dtype=torch.uint8).to(dev)
    return packed, scale


def build(dev):
    torch.manual_seed(20261018)
    gen = torch.Generator().manual_seed(20261018)
    tc = tiny_config(K.load_text_config())
    if os.environ.get("KIMI_L1_ALL_MLA") == "1":     # noise check: no fla/Triton kernels, every layer eager MLA
        la = dict(tc.linear_attn_config)
        la.update(full_attn_layers=list(range(1, tc.num_hidden_layers + 1)), kda_layers=[])
        tc.linear_attn_config = la
    model = K.model_class()(tc)
    model.config._attn_implementation = "eager"
    model = model.to(dev, torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    act = K._situ(tc)
    E, H, I = tc.num_experts, tc.routed_expert_hidden_size, tc.moe_intermediate_size
    for layer in model.model.layers:
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is None:
            continue
        P = {}
        for w, (o, i) in {"w1": (I, H), "w3": (I, H), "w2": (H, I)}.items():
            P[w + "p"], P[w + "s"] = random_mxfp4(E, o, i, gen, dev)
        moe._packed, moe._act = P, act
        moe.forward = types.MethodType(K.moe_forward, moe)
        if os.environ.get("KIMI_L1_WCACHE") == "1":   # the real run's unpack-once expert cache (kimi_stream._cached_weight)
            moe._wcache = {}
    return tc, model


def run_layer(layer, h, br, mask_for, pos):
    B = h.shape[0]
    return layer(h, attention_mask=None if layer.is_linear_attn else mask_for(B), position_ids=pos.unsqueeze(0).expand(B, -1),
                 past_key_values=None, cache_position=pos, block_residual=br)


def set_plain(model, plain):
    for layer in model.model.layers:
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is not None:
            moe.forward = types.MethodType(lambda self, x, _p=plain: K.moe_forward(self, x, plain=_p), moe)


def main():
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False     # torch matmul and cuDNN conv in true fp32; fla's Triton kernels
    torch.backends.cudnn.allow_tf32 = False           # choose their own dot precision (TF32 by default)
    tc, model = build(dev)
    mm, d = model.model, tc.hidden_size
    from transformers.masking_utils import create_causal_mask
    ids = torch.randint(3, tc.vocab_size, (1, T), device=dev, generator=torch.Generator(device=dev).manual_seed(7))
    pos = torch.arange(T, device=dev)
    masks = {}

    def mask_for(B):
        if B not in masks:
            emb = torch.zeros(B, T, d, device=dev)
            masks[B] = create_causal_mask(config=model.config, input_embeds=emb, attention_mask=None, cache_position=pos,
                                          past_key_values=None, position_ids=pos.unsqueeze(0).expand(B, -1))
        return masks[B]

    h0 = mm.embed_tokens(ids).detach()
    br0 = h0.new_zeros(T, 0, d)
    nL = len(mm.layers)

    # ---- reference: one graph, plain experts ----
    set_plain(model, True)
    h = h0.clone().requires_grad_(True)
    br = br0.clone().requires_grad_(True)
    states = []
    for layer in mm.layers:
        # A layer that opens no block returns the SAME blocks tensor it was given, so without a fresh node per layer
        # every layer's 'input blocks' would be one tensor and retain_grad would give its TOTAL gradient (including
        # this layer's own read), not the partial at this layer's input. clone() makes S_l its own graph node.
        h, br = h.clone(), br.clone()
        h.retain_grad(); br.retain_grad()
        states.append((h, br))
        h, br = run_layer(layer, h, br, mask_for, pos)
    y = mm._apply_output_attn_res(h, br)
    ref_p = torch.zeros(nL, d, d, device=dev)
    ref_b = [torch.zeros(s[1].shape[1], d, d, device=dev) for s in states]
    for i in range(d):
        v = torch.zeros_like(y)
        v[..., i] = 1.0
        grads = torch.autograd.grad(y, [t for s in states for t in s], grad_outputs=v, retain_graph=True,
                                    allow_unused=True)
        for L in range(nL):
            gp, gb = grads[2 * L], grads[2 * L + 1]
            ref_p[L, i] = gp[0].mean(0) if gp is not None else 0
            if gb is not None and gb.shape[1]:
                ref_b[L][:, i] = gb.mean(0)        # [T, nb, d] -> [nb, d]
    del y, states

    # ---- streamed: no-graph forward storing states, then chunked batched vjp from the top, ExpertLinear experts ----
    set_plain(model, False)
    PIN = os.environ.get("KIMI_L1_PIN") == "1"      # pin MoE routing to the batch-1 forward's choice (as the real run)
    stored, h, br = [], h0, br0
    choice = [None] * nL
    with torch.no_grad():
        for L, layer in enumerate(mm.layers):
            stored.append((h, br))
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is not None:
                moe._record = []
            h, br = run_layer(layer, h, br, mask_for, pos)
            if moe is not None:
                choice[L] = moe._record[0]
                moe._record = None
    top = (h, br)
    flips = {}

    def expand(h1, br1, R):
        nb = br1.shape[1]
        return (h1.expand(R, T, d).contiguous().requires_grad_(True),
                br1.unsqueeze(0).expand(R, T, nb, d).reshape(R * T, nb, d).contiguous().requires_grad_(True))

    results = {}
    chunk_sizes = tuple(int(x) for x in os.environ.get("KIMI_L1_RS", "16,64").split(","))
    for R in chunk_sizes:
        st_p = torch.zeros(nL, d, d, device=dev)
        st_b = [torch.zeros(s[1].shape[1], d, d, device=dev) for s in stored]
        for c0 in range(0, d, R):
            rows = list(range(c0, min(d, c0 + R)))
            r = len(rows)
            hT, bT = expand(*top, r)
            yy = mm._apply_output_attn_res(hT, bT)
            v = torch.zeros_like(yy)
            for k, i in enumerate(rows):
                v[k, :, i] = 1.0
            g_h, g_b = torch.autograd.grad(yy, [hT, bT], grad_outputs=v, allow_unused=True)
            for L in range(nL - 1, -1, -1):
                hi, bi = expand(*stored[L], r)
                moe = getattr(mm.layers[L], "block_sparse_moe", None)
                if moe is not None:
                    moe._record = []
                    if PIN:
                        moe._pin = choice[L].repeat(r, 1)
                ho, bo = run_layer(mm.layers[L], hi, bi, mask_for, pos)
                if moe is not None:
                    used = moe._record[0]
                    want = choice[L].repeat(r, 1)
                    n = int((used.sort(-1).values != want.sort(-1).values).any(-1).sum())
                    flips[(R, L)] = flips.get((R, L), 0) + n
                    moe._record = None
                    moe._pin = None
                outs, cots = [ho], [g_h if g_h is not None else torch.zeros_like(ho)]
                if bo.shape[1]:
                    outs.append(bo)
                    cots.append(g_b if g_b is not None else torch.zeros_like(bo))
                gi = torch.autograd.grad(outs, [hi, bi], grad_outputs=cots, allow_unused=True)
                g_h = gi[0] if gi[0] is not None else torch.zeros_like(hi)
                g_b = gi[1] if gi[1] is not None else torch.zeros_like(bi)
                st_p[L, rows] = g_h.mean(1)                                   # [r, T, d] -> [r, d]
                if bi.shape[1]:
                    st_b[L][:, rows] = g_b.view(r, T, -1, d).mean(1).permute(1, 0, 2)   # -> [nb, r, d]
        results[R] = (st_p, st_b)

    def rel(a, b):
        den = float(b.abs().max())
        return float((a - b).abs().max()) / den if den > 0 else float((a - b).abs().max())

    rows_out, ok = [], True
    for R, (st_p, st_b) in results.items():
        for L in range(nL):
            e_p = rel(st_p[L], ref_p[L])
            e_b = [rel(st_b[L][m], ref_b[L][m]) for m in range(st_b[L].shape[0])]
            lens_s = st_p[L] + st_b[L].sum(0)
            lens_r = ref_p[L] + ref_b[L].sum(0)
            e_l = rel(lens_s, lens_r)
            worst = max([e_p, e_l] + e_b)
            ok &= worst <= (TOL_EXACT if R == 1 else TOL_BATCHED)
            rows_out.append({"R": R, "L": L, "kind": "KDA" if mm.layers[L].is_linear_attn else "MLA",
                             "blocks": len(e_b), "rel_prefix": f"{e_p:.2e}", "rel_blocks": [f"{x:.2e}" for x in e_b],
                             "rel_lens": f"{e_l:.2e}", "ref_lens_max": round(float(lens_r.abs().max()), 4)})
    print(json.dumps({"tol": {"R=1": TOL_EXACT, "batched": TOL_BATCHED}, "pass": ok, "d": d, "T": T, "layers": nL, "pinned": PIN,
                      "routing_flips_vs_forward": {f"R{R}_L{L}": n for (R, L), n in sorted(flips.items())},
                      "rows": rows_out}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}, indent=1))
        sys.exit(2)
