#!/usr/bin/env python3
"""kimi_stream.py -- stream Kimi-K3's text model one decoder layer at a time onto one GPU.

Kimi-K3 (1,454 GB) does not fit in a 96 GB GPU + 256 GB RAM. As for GLM-5.3 (glm53/glm53_stream.py), the text model
(KimiLinearForCausalLM, the snapshot's own code) is built on the meta device and single pieces of it are materialised
from the local safetensors: embeddings, one decoder layer, the final norm and lm_head.
The checkpoint directory (a local copy of moonshotai/Kimi-K3, which also supplies the modelling code through
trust_remote_code) is taken from the KIMI_K3_CKPT environment variable, or passed explicitly.

What differs from GLM-5.3:
- Checkpoint names carry a 'language_model.' prefix; the vision tower is never read.
- Only the routed experts are quantised: MXFP4 (compressed-tensors 'mxfp4-pack-quantized'): weight_packed U8 holds two
  FP4 E2M1 codes per byte (element 2j in the LOW nibble, 2j+1 in the HIGH nibble), weight_scale U8 holds one E8M0
  exponent per 32 elements along the input dimension: w = e2m1(code) * 2**(scale - 127).
- 896 experts at bf16 would be ~59 GB per layer, so experts stay PACKED on the GPU (~16 GB per layer) and are unpacked
  per expert inside the MoE forward (MoE.forward below), which, unlike the snapshot's @torch.no_grad() moe_infer, keeps
  autograd through the experts (the lens needs it). Routing (KimiMoEGate) and the expert math (KimiBlockSparseMLP,
  'situ' activation) are the snapshot's own modules.
"""
from __future__ import annotations

import json
import os

import torch
from safetensors import safe_open

CKPT = os.environ.get("KIMI_K3_CKPT")  # local Kimi-K3 snapshot directory; no default
PREFIX = "language_model."
GROUP = 32

# FP4 E2M1: code bit 3 is the sign; bits 2..0 index the magnitude.
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def require_ckpt(ckpt):
    """The snapshot directory, or a clear error when neither an argument nor KIMI_K3_CKPT gives one."""
    if not ckpt:
        raise SystemExit("no Kimi-K3 snapshot: set KIMI_K3_CKPT to the local snapshot directory")
    return ckpt


def load_text_config(ckpt: str = CKPT):
    """The language model's config (KimiLinearConfig) via the snapshot's own configuration code."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(require_ckpt(ckpt), trust_remote_code=True)
    tc = cfg.text_config
    tc._attn_implementation = "eager"   # the class declares no SDPA support (measured: ValueError at build); eager is plain autograd
    return tc


def model_class(ckpt: str = CKPT):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    return get_class_from_dynamic_module("modeling_kimi_linear.KimiLinearForCausalLM", require_ckpt(ckpt))


def build_skeleton(tc, ckpt: str = CKPT):
    """KimiLinearForCausalLM with every parameter on the meta device. quantization_config is ignored on purpose:
    from_pretrained is never called, so every Linear stays a plain nn.Linear."""
    cls = model_class(ckpt)
    with torch.device("meta"):
        model = cls(tc)
    # KimiLinearModel.__init__ (the snapshot's modelling code) forces "flash_attention_2" whatever was asked; the MLA
    # layers read config._attn_implementation at CALL time, so set it back: eager is plain autograd and flash-attn is absent.
    model.config._attn_implementation = "eager"
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def full_attention_layers(tc) -> list[int]:
    """0-BASED indices of the MLA layers. linear_attn_config lists them 1-based (measured: 0-based layer 3 holds
    MLA weights while the list says 4). Cross-checked against each built layer's is_linear_attn."""
    return [i - 1 for i in tc.linear_attn_config["full_attn_layers"]]


class Checkpoint:
    def __init__(self, ckpt: str = CKPT):
        self.ckpt = ckpt = require_ckpt(ckpt)
        self.wmap = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
        self._h = {}

    def names(self, prefix: str) -> list[str]:
        return sorted(n for n in self.wmap if n.startswith(prefix))

    def handle(self, shard: str):
        if shard not in self._h:
            self._h[shard] = safe_open(os.path.join(self.ckpt, shard), framework="pt", device="cpu")
        return self._h[shard]

    def get(self, name: str) -> torch.Tensor:
        return self.handle(self.wmap[name]).get_tensor(name)


def unpack_mxfp4(packed: torch.Tensor, scale: torch.Tensor, out_dtype=torch.bfloat16) -> torch.Tensor:
    """[out, in/2] U8 codes + [out, in/32] U8 E8M0 exponents -> [out, in] out_dtype. Vectorised (lookup table)."""
    lut = torch.tensor(E2M1 + tuple(-v for v in E2M1), dtype=torch.float32, device=packed.device)
    lo = (packed & 0x0F).long()
    hi = (packed >> 4).long()
    codes = torch.stack((lo, hi), dim=-1).reshape(packed.shape[0], packed.shape[1] * 2)
    vals = lut[codes]
    r, c = vals.shape
    if c != scale.shape[1] * GROUP:
        raise ValueError(f"packed {tuple(packed.shape)} / scale {tuple(scale.shape)} do not match group {GROUP}")
    s = torch.exp2(scale.float() - 127.0)
    return (vals.view(r, c // GROUP, GROUP) * s[:, :, None]).reshape(r, c).to(out_dtype)


def unpack_mxfp4_reference(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Independent decoder for checking: decodes each code's sign/exponent/mantissa bits arithmetically (no lookup
    table) and applies the scale with ldexp, one element order written out explicitly."""
    p = packed.to(torch.int32)
    out_rows, half = p.shape
    codes = torch.empty((out_rows, half * 2), dtype=torch.int32, device=p.device)
    codes[:, 0::2] = p & 0xF
    codes[:, 1::2] = (p >> 4) & 0xF
    sign = 1.0 - 2.0 * ((codes >> 3) & 1).float()
    e = ((codes >> 1) & 0x3).float()
    m = (codes & 1).float()
    mag = torch.where(e == 0, m * 0.5, (1.0 + m * 0.5) * torch.exp2(e - 1.0))   # E2M1: bias 1, subnormal 0/0.5
    expo = (scale.to(torch.int32) - 127).repeat_interleave(GROUP, dim=1)
    return torch.ldexp(sign * mag, expo).to(torch.bfloat16)


def a_log_96(t: torch.Tensor, num_heads: int) -> torch.Tensor:
    """KDA A_log is stored with 128 entries; the model has num_heads (96) value heads and fla's chunk_kda wants [HV].
    Measured: entries 96..127 are exactly 0.0 in layers 0-2 (padding). Slice ONLY if the tail is exactly
    zero; anything else is an error, never a silent truncation."""
    if t.shape[0] == num_heads:
        return t
    if t.shape[0] < num_heads or torch.count_nonzero(t[num_heads:]).item() != 0:
        raise ValueError(f"A_log {tuple(t.shape)}: tail beyond {num_heads} heads is not all zero")
    return t[:num_heads].clone()


# ---------------------------------------------------------------- step 2: layers and the differentiable MoE path

class ExpertLinear(torch.autograd.Function):
    """y = x @ W.T with W unpacked from MXFP4 in forward AND again in backward, so autograd keeps only the packed
    bytes (a reference) instead of a bf16 copy of every used expert (~66 MB per expert triple)."""

    @staticmethod
    def forward(ctx, x, packed, scale):
        ctx.save_for_backward(packed, scale)
        return torch.nn.functional.linear(x, unpack_mxfp4(packed, scale, x.dtype))

    @staticmethod
    def backward(ctx, g):
        packed, scale = ctx.saved_tensors
        return g @ unpack_mxfp4(packed, scale, g.dtype), None, None


class WeightCache(dict):
    """A wcache with a byte budget: past it, weights are not cached and that expert takes the unpack-per-call path.
    (Measured on a 4-layer smoke run: an uncapped cache took peak from 53.7 to 90.1 GiB of the card's 95.6.)"""

    def __init__(self, max_bytes, headroom_bytes=None, device=None):
        super().__init__()
        self.max_bytes, self.nbytes, self.misses_over_budget = max_bytes, 0, 0
        # headroom (optional): also refuse to cache once allocated + this weight would leave less than headroom_bytes
        # of the card free, so the cap follows what each layer actually holds (full depth OOM'd at a fixed 30 GiB).
        self.headroom, self.device = headroom_bytes, device
        self.total = torch.cuda.get_device_properties(device).total_memory if headroom_bytes is not None else None

    def room(self, size):
        if self.nbytes + size > self.max_bytes:
            return False
        if self.headroom is not None and torch.cuda.memory_allocated(self.device) + size > self.total - self.headroom:
            return False
        return True


def _cached_weight(wcache, P, w, e, dtype):
    """Expert e's weight w unpacked ONCE and kept in wcache (routing is pinned, so the experts used at a layer are
    the same for every chunk of a pass; the cache lives on the MoE module and is freed with the layer). None when a
    WeightCache's budget is spent: the caller then uses ExpertLinear, the same values."""
    k = (w, e, dtype)
    W = wcache.get(k)
    if W is None:
        packed = P[w + "p"][e]
        size = packed.shape[0] * packed.shape[1] * 2 * torch.tensor([], dtype=dtype).element_size()
        capped = isinstance(wcache, WeightCache)
        if capped and not wcache.room(size):
            wcache.misses_over_budget += 1
            return None
        W = wcache[k] = unpack_mxfp4(packed, P[w + "s"][e], dtype)
        if capped:
            wcache.nbytes += size
    return W


def _expert_mlp(x, P, e, act, plain=False, wcache=None):
    """One routed expert, as KimiBlockSparseMLP.forward with hidden_act 'situ': act(cat(w1 x, w3 x)) -> w2.
    wcache (a dict; the real-model lens run): unpacked bf16 weights through plain F.linear, the same values
    ExpertLinear computes."""
    if wcache is not None and not plain:
        def lin(h, w):
            W = _cached_weight(wcache, P, w, e, h.dtype)
            if W is None:
                return ExpertLinear.apply(h, P[w + "p"][e], P[w + "s"][e])
            return torch.nn.functional.linear(h, W)
    elif plain:   # dequantised weights through plain F.linear: the reference for the gradient check
        lin = lambda h, w: torch.nn.functional.linear(h, unpack_mxfp4(P[w + "p"][e], P[w + "s"][e], h.dtype))
    else:
        lin = lambda h, w: ExpertLinear.apply(h, P[w + "p"][e], P[w + "s"][e])
    return lin(act(torch.cat([lin(x, "w1"), lin(x, "w3")], dim=-1)), "w2")


def routed_experts(x, topk_idx, topk_weight, P, act, plain=False, wcache=None):
    """The snapshot's moe_infer, op for op (argsort -> per-expert batches -> scatter back -> fp32 weighted sum -> bf16),
    but with autograd and packed experts. The per-expert batches come from ONE torch.split (its backward is one cat;
    per-expert slicing made each slice's backward a full-size zero gradient, as profiled)."""
    T, K = topk_idx.shape
    idxs = topk_idx.view(-1).argsort()
    sorted_tokens = x[idxs // K]
    counts = torch.bincount(topk_idx.view(-1), minlength=len(P["w1p"])).tolist()   # P[...] is a stacked tensor or a list of per-expert views
    outs = []
    for e, (n, xe) in enumerate(zip(counts, torch.split(sorted_tokens, counts))):
        if n == 0:
            continue
        outs.append(_expert_mlp(xe, P, e, act, plain, wcache))
    outs = torch.cat(outs, dim=0)
    new_x = torch.empty_like(outs)
    new_x[idxs] = outs
    return (new_x.view(T, K, -1).type(topk_weight.dtype) * topk_weight.unsqueeze(-1)).sum(dim=1).type(new_x.dtype)


def gate_pinned(gate, hidden_states, topk_idx):
    """KimiMoEGate.forward with the expert CHOICE fixed to topk_idx (the batch-1 forward's), the weights recomputed:
    sigmoid scores gathered at those indices, renormalised, scaled -- op for op as the snapshot's gate, so the
    weights keep their gradient and only the (non-differentiable) top-k selection is pinned. (Batched recompute in
    bf16 can flip routing; measured on the real model, batch 1 against batched.)"""
    h = hidden_states.shape[-1]
    logits = torch.nn.functional.linear(hidden_states.reshape(-1, h).type(torch.float32), gate.weight.type(torch.float32))
    if gate.moe_router_activation_func == "sigmoid":
        scores = logits.sigmoid()
    else:
        scores = logits.softmax(dim=1)
    topk_weight = scores.gather(1, topk_idx)
    if gate.top_k > 1 and gate.moe_renormalize:
        topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
    return topk_idx, topk_weight * gate.routed_scaling_factor


def moe_forward(self, hidden_states, plain=False):
    """Replacement for KimiSparseMoeBlock.forward (bound per layer by materialise_layer). Same structure: gate ->
    latent down-proj -> routed experts -> norm -> latent up-proj -> + shared experts.
    Pinning: if self._pin is a tensor [tokens, top_k], those experts are used (gate_pinned) instead of the gate's
    choice; if self._record is a list, the choice made is appended to it. Neither is set by default."""
    identity, orig_shape = hidden_states, hidden_states.shape
    pin = getattr(self, "_pin", None)
    if pin is not None:
        topk_idx, topk_weight = gate_pinned(self.gate, hidden_states, pin)
    else:
        topk_idx, topk_weight = self.gate(hidden_states)
    rec = getattr(self, "_record", None)
    if rec is not None:
        rec.append(topk_idx.detach().clone())
    x = hidden_states.view(-1, hidden_states.shape[-1])
    if self.use_latent_moe:
        x = self.routed_expert_down_proj(x)
    y = routed_experts(x, topk_idx, topk_weight, self._packed, self._act, plain, getattr(self, "_wcache", None))
    if self.use_latent_moe:
        if self.latent_moe_use_norm:
            y = self.routed_expert_norm(y)
        y = self.routed_expert_up_proj(y)
    y = y.view(*orig_shape)
    if self.config.num_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y


def _situ(tc):
    """The experts' activation module, built from the snapshot's own class (it holds only constants)."""
    import sys
    mod = sys.modules[model_class().__module__]
    return mod.KimiBlockSparseMLP(tc, hidden_size=8, intermediate_size=8).act_fn


def materialise_layer(model, ck: Checkpoint, idx: int, device, tc) -> dict:
    """Load decoder layer idx onto `device`: every non-expert tensor as stored (bf16, or fp32 where stored fp32),
    A_log sliced by a_log_96, and the routed experts kept PACKED as [E, out, in/2] / [E, out, in/32] U8 on the device,
    with KimiSparseMoeBlock.forward replaced by moe_forward. Returns timings and bytes."""
    import time
    import types
    layer = model.model.layers[idx]
    pre = f"{PREFIX}model.layers.{idx}."
    names = ck.names(pre)
    t0 = time.perf_counter()
    sd, experts = {}, {}
    for n in names:
        rel = n[len(pre):]
        if ".experts." in rel:
            e, w, wk = rel.split(".experts.")[1].split(".")      # "12.w1.weight_packed" -> "12", "w1", "weight_packed"
            kind = wk.split("_", 1)[1]                            # "packed" | "scale"
            experts.setdefault((w, kind), {})[int(e)] = ck.get(n)
            continue
        t = ck.get(n)
        if rel == "self_attn.A_log":
            t = a_log_96(t, tc.linear_attn_config["num_heads"])
        sd[rel] = t.to(device)
    t1 = time.perf_counter()
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if ".experts." not in m]
    if missing or unexpected:
        raise RuntimeError(f"layer {idx}: missing={missing} unexpected={unexpected}")
    if experts:
        moe = layer.block_sparse_moe
        E = tc.num_experts
        P = {}
        for (w, kind), d in experts.items():
            if sorted(d) != list(range(E)):
                raise RuntimeError(f"layer {idx}: {w}.{kind} has {len(d)} experts, expected {E}")
            P[w + ("p" if kind == "packed" else "s")] = torch.stack([d[e] for e in range(E)]).to(device)
        moe._packed, moe._act = P, _situ(tc)
        moe.forward = types.MethodType(moe_forward, moe)
    for p in layer.parameters():
        p.requires_grad_(False)
    torch.cuda.synchronize(device)
    t2 = time.perf_counter()
    nbytes = sum(t.numel() * t.element_size() for t in sd.values())
    if experts:
        nbytes += sum(t.numel() * t.element_size() for t in layer.block_sparse_moe._packed.values())
    return {"layer": idx, "read_s": round(t1 - t0, 2), "to_device_s": round(t2 - t1, 2), "gpu_bytes": nbytes,
            "kind": ("KDA" if layer.is_linear_attn else "MLA") + ("+MoE" if experts else "+dense")}


def free_layer(model, idx: int):
    layer = model.model.layers[idx]
    if hasattr(layer, "block_sparse_moe"):
        for k in ("_packed", "_act", "_wcache"):
            layer.block_sparse_moe.__dict__.pop(k, None)
        layer.block_sparse_moe.__dict__.pop("forward", None)
    layer.to_empty(device="meta")


# ---------------------------------------------------------------- fast path: GLM-5.3's Streamer

def fast_streamer(tc, device, layers=None, ckpt: str = CKPT, **kw):
    """Background O_DIRECT read + pinned upload of whole decoder layers, two ahead of the caller, with
    glm53/glm53_reader.Streamer (checkpoint-agnostic; U8 supported). Returns (streamer, index)."""
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repository root
    if root not in sys.path:
        sys.path.insert(0, root)
    from glm53 import glm53_reader as R
    idx = R.SafetensorsIndex(require_ckpt(ckpt))
    layers = range(tc.num_hidden_layers) if layers is None else layers
    jobs = [(L, idx.plan(f"{PREFIX}model.layers.{L}.")) for L in layers]
    return R.Streamer(idx, jobs, device, **kw), idx


def materialise_from_piece(model, piece, tc) -> dict:
    """As materialise_layer, from a Streamer piece already on the GPU: non-expert tensors are COPIED out of the
    buffer (it is reused), routed experts stay as VIEWS into it (no stack, no copy), so the caller must not
    release the piece until this layer's compute (and any backward through it) is done."""
    import types
    idx = piece.key
    layer = model.model.layers[idx]
    pre = f"{PREFIX}model.layers.{idx}."
    sd, experts = {}, {}
    for n in piece.plan.names:
        rel = n[len(pre):]
        if ".experts." in rel:
            e, w, wk = rel.split(".experts.")[1].split(".")
            experts.setdefault(w + ("p" if wk.split("_", 1)[1] == "packed" else "s"), {})[int(e)] = piece.get(n)
            continue
        t = piece.get(n)
        if rel == "self_attn.A_log":
            t = a_log_96(t, tc.linear_attn_config["num_heads"])
        sd[rel] = t.clone()
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if ".experts." not in m]
    if missing or unexpected:
        raise RuntimeError(f"layer {idx}: missing={missing} unexpected={unexpected}")
    if experts:
        E = tc.num_experts
        P = {}
        for k, d in experts.items():
            if sorted(d) != list(range(E)):
                raise RuntimeError(f"layer {idx}: {k} has {len(d)} experts, expected {E}")
            P[k] = [d[e] for e in range(E)]
        moe = layer.block_sparse_moe
        moe._packed, moe._act = P, _situ(tc)
        moe.forward = types.MethodType(moe_forward, moe)
    for p in layer.parameters():
        p.requires_grad_(False)
    return {"layer": idx, "kind": ("KDA" if layer.is_linear_attn else "MLA") + ("+MoE" if experts else "+dense"),
            **{k: round(v, 3) for k, v in piece.info.items() if k.endswith("_s")}}
