#!/usr/bin/env python3
"""glm53_stream.py -- stream GLM-5.3 (FP8 block-scaled) one decoder layer at a time into bf16 on a GPU.

The GLM-5.3 checkpoint (GlmMoeDsaForCausalLM, 78 layers + 1 MTP layer, 755 GB of FP8 e4m3 with
128x128 block scales) does not fit in two 96 GB GPUs + 256 GB RAM at once. This module builds the
transformers model skeleton on the meta device, then materialises single pieces of it (embeddings,
one decoder layer, final norm, lm_head) from the local safetensors shards, dequantising every FP8
tensor that has a sibling `weight_scale_inv` to bf16 (128x128 blocks; cross-checked against
transformers' Fp8Dequantize, which cannot handle the ragged-edge blocks this checkpoint has).
A materialised layer can be freed again with `free_layer`, which turns it back into meta tensors.

Per-expert checkpoint tensors (mlp.experts.<e>.{gate,up,down}_proj.weight) are packed into the
fused 3-D parameters transformers' GlmMoeDsaExperts expects, following transformers'
conversion_mapping for glm_moe_dsa (-> qwen2_moe): gate_up_proj[e] = cat(gate[e], up[e], dim=0),
down_proj[e] = down[e].

The checkpoint directory (a local copy of zai-org/GLM-5.3) is taken from the GLM53_CKPT environment
variable, or passed explicitly.
"""
from __future__ import annotations

import json
import os
import re
import time

import torch
from safetensors import safe_open

CKPT = os.environ.get("GLM53_CKPT")  # local GLM-5.3 checkpoint directory; no default


def require_ckpt(ckpt):
    """The checkpoint directory, or a clear error when neither an argument nor GLM53_CKPT gives one."""
    if not ckpt:
        raise SystemExit("no GLM-5.3 checkpoint: set GLM53_CKPT to the local checkpoint directory (or pass --ckpt)")
    return ckpt

FP8_DTYPES = {torch.float8_e4m3fn}


def load_config(ckpt: str = CKPT, attn_impl: str = "sdpa"):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(require_ckpt(ckpt))
    cfg._attn_implementation = attn_impl
    return cfg


def build_skeleton(cfg):
    """GlmMoeDsaForCausalLM with every parameter on the meta device (no memory).

    The quantization_config in config.json is ignored here on purpose: we never call
    from_pretrained, so no FP8Linear replacement happens; all Linear modules stay plain bf16
    nn.Linear and receive dequantised weights."""
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaForCausalLM

    with torch.device("meta"):
        model = GlmMoeDsaForCausalLM(cfg)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class Checkpoint:
    """Reads named tensors out of the sharded safetensors checkpoint."""

    def __init__(self, ckpt: str = CKPT):
        self.ckpt = ckpt = require_ckpt(ckpt)
        self.wmap: dict[str, str] = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))[
            "weight_map"
        ]
        self._handles: dict[str, object] = {}

    def names(self, prefix: str) -> list[str]:
        return sorted(n for n in self.wmap if n.startswith(prefix))

    def _h(self, shard: str):
        if shard not in self._handles:
            self._handles[shard] = safe_open(os.path.join(self.ckpt, shard), framework="pt", device="cpu")
        return self._handles[shard]

    def get(self, name: str) -> torch.Tensor:
        return self._h(self.wmap[name]).get_tensor(name)

    def nbytes(self, prefix: str) -> int:
        tot = 0
        for n in self.names(prefix):
            sl = self._h(self.wmap[n]).get_slice(n)
            shape = sl.get_shape()
            dt = sl.get_dtype()
            el = {"F8_E4M3": 1, "BF16": 2, "F16": 2, "F32": 4, "I64": 8, "I32": 4, "U8": 1}[dt]
            k = el
            for s in shape:
                k *= s
            tot += k
        return tot


BLOCK = (128, 128)  # quantization_config.weight_block_size


def dequant_fp8(q: torch.Tensor, scale_inv: torch.Tensor, out_dtype=torch.bfloat16, block=BLOCK) -> torch.Tensor:
    """Block-scaled FP8 -> out_dtype with the checkpoint's 128x128 blocks: w = q * scale_inv[block].

    Handles ragged edge blocks (e.g. kv_a_proj_with_mqa is [576, 6144] with a [5, 48] scale grid:
    576 = 4.5 blocks). transformers' Fp8Dequantize._dequantize_one derives the block from the
    scale-grid shape and REFUSES such tensors ("not divisible by scale grid"), measured 2026-10-09,
    so it is used only as a cross-check on divisible shapes (dequant_fp8_transformers)."""
    r, c = q.shape
    br, bc = block
    sr, sc = scale_inv.shape
    if sr != -(-r // br) or sc != -(-c // bc):
        raise ValueError(f"scale grid {tuple(scale_inv.shape)} does not match weight {tuple(q.shape)} / {block}")
    s = scale_inv.float()
    if r % br == 0 and c % bc == 0:
        return (q.float().view(sr, br, sc, bc) * s[:, None, :, None]).to(out_dtype).view(r, c)
    s = s.repeat_interleave(br, 0).repeat_interleave(bc, 1)[:r, :c]
    return (q.float() * s).to(out_dtype)


_DEQ = None


def dequant_fp8_transformers(q: torch.Tensor, scale_inv: torch.Tensor, out_dtype=torch.bfloat16) -> torch.Tensor:
    """transformers' own Fp8Dequantize._dequantize_one (divisible shapes only), for cross-checking."""
    global _DEQ
    if _DEQ is None:
        from transformers.integrations.finegrained_fp8 import Fp8Dequantize

        _DEQ = Fp8Dequantize(None)
    return _DEQ._dequantize_one(q, scale_inv, output_dtype=out_dtype)


def dequant_fp8_reference(q: torch.Tensor, scale_inv: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Independent dequantiser for checking: expand each scale over its 128x128 block and multiply."""
    r, c = q.shape
    s = scale_inv.float().repeat_interleave(block, 0).repeat_interleave(block, 1)[:r, :c]
    return (q.float() * s).to(torch.bfloat16)


_EXPERT = re.compile(r"mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def _load_one(get, name: str, scales: set) -> torch.Tensor:
    """One tensor via `get(name)` (already on the target device). FP8 tensors are dequantised to bf16
    (a new tensor); anything else is cloned, because `get` may return a view of a buffer that the
    caller will reuse (glm53_reader.Piece.get)."""
    t = get(name)
    if t.dtype in FP8_DTYPES:
        sn = name + "_scale_inv"
        if sn not in scales:
            raise RuntimeError(f"FP8 tensor without scale: {name}")
        return dequant_fp8(t, get(sn))
    return t.clone()


def _materialise(get, names: list, prefix: str, *, fp32_names=(), skip=None) -> dict[str, torch.Tensor]:
    """All tensors in `names` (which all start with `prefix`; except names matching `skip`), FP8
    ones dequantised to bf16, keys relative to prefix."""
    out = {}
    scales = {n for n in names if n.endswith("_scale_inv")}
    for n in names:
        if n in scales:
            continue
        rel = n[len(prefix):]
        if skip is not None and skip.match(rel):
            continue
        t = _load_one(get, n, scales)
        if any(rel.endswith(f) for f in fp32_names):
            t = t.float()
        out[rel] = t
    return out


def _ckpt_getter(ck: "Checkpoint", device):
    return lambda n: ck.get(n).to(device, non_blocking=True)


def assemble_layer(model, idx: int, names: list, get, device, *, dtype=torch.bfloat16) -> dict:
    """Materialise model.model.layers[idx] on `device` from tensors given by `get(name)` (on device).

    `names` are the checkpoint names under "model.layers.{idx}.". Routed experts are dequantised
    one projection at a time straight into the fused [E, 2I, H] / [E, H, I] parameters, so the peak
    is the resident layer plus one projection's fp32 temporary (not two copies of the experts)."""
    layer = model.model.layers[idx]
    prefix = f"model.layers.{idx}."
    if any(not n.startswith(prefix) for n in names):
        raise ValueError(f"layer {idx}: names outside {prefix}")
    scales = {n for n in names if n.endswith("_scale_inv")}
    t0 = time.perf_counter()
    torch.cuda.current_stream(device).synchronize()  # stream, not device: the reader copies on its own stream
    sd = _materialise(get, names, prefix, fp32_names=("indexer.weights_proj.weight",), skip=_EXPERT)

    expert_ids = sorted({int(m.group(1)) for n in names if (m := _EXPERT.match(n[len(prefix):]))})
    if expert_ids:
        n_e = len(expert_ids)
        if expert_ids != list(range(model.config.n_routed_experts)):
            raise RuntimeError(f"layer {idx}: experts {n_e} found, expected 0..{model.config.n_routed_experts - 1}")
        H, I = model.config.hidden_size, model.config.moe_intermediate_size
        gate_up = torch.empty((n_e, 2 * I, H), dtype=dtype, device=device)
        down = torch.empty((n_e, H, I), dtype=dtype, device=device)
        for e in expert_ids:
            ep = f"{prefix}mlp.experts.{e}."
            gate_up[e, :I].copy_(_load_one(get, ep + "gate_proj.weight", scales))
            gate_up[e, I:].copy_(_load_one(get, ep + "up_proj.weight", scales))
            down[e].copy_(_load_one(get, ep + "down_proj.weight", scales))
        sd["mlp.experts.gate_up_proj"] = gate_up
        sd["mlp.experts.down_proj"] = down
    torch.cuda.current_stream(device).synchronize()
    t1 = time.perf_counter()

    # e_score_correction_bias stays fp32 as stored (transformers: _keep_in_fp32_modules_strict);
    # indexer.weights_proj is upcast to fp32 above (transformers: _keep_in_fp32_modules).
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"layer {idx}: missing={missing} unexpected={unexpected}")
    for p in layer.parameters():
        p.requires_grad_(False)
    torch.cuda.current_stream(device).synchronize()
    t2 = time.perf_counter()
    return {
        "layer": idx,
        "read_dequant_s": t1 - t0,
        "pack_assign_s": t2 - t1,
        "param_bytes": sum(p.numel() * p.element_size() for p in layer.parameters())
        + sum(b.numel() * b.element_size() for b in layer.buffers()),
    }


def load_layer(model, ck: Checkpoint, idx: int, device, *, dtype=torch.bfloat16) -> dict:
    """Materialise model.model.layers[idx] on `device` straight from the checkpoint (safetensors
    get_tensor, one tensor at a time). Returns timing/bytes info. The fast streamed path is
    glm53_reader.Streamer + assemble_layer."""
    prefix = f"model.layers.{idx}."
    info = assemble_layer(model, idx, ck.names(prefix), _ckpt_getter(ck, device), device, dtype=dtype)
    info["disk_bytes"] = ck.nbytes(prefix)
    return info


def free_layer(model, idx: int):
    """Return layer idx to the meta device, releasing its GPU memory."""
    model.model.layers[idx].to_empty(device="meta")


def assemble_named(module: torch.nn.Module, names: list, prefix: str, get):
    """Materialise a non-layer module (embed_tokens, norm, lm_head) whose tensors are all bf16."""
    raw = _materialise(get, names, prefix)
    missing, unexpected = module.load_state_dict(raw, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"{prefix}: missing={missing} unexpected={unexpected}")
    for p in module.parameters():
        p.requires_grad_(False)


def load_named(module: torch.nn.Module, ck: Checkpoint, prefix: str, device):
    """assemble_named straight from the checkpoint."""
    assemble_named(module, ck.names(prefix), prefix, _ckpt_getter(ck, device))


def rotary(cfg, device):
    """The model's rotary embedding, built off-meta so its inv_freq buffer is real."""
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaRotaryEmbedding

    return GlmMoeDsaRotaryEmbedding(cfg).to(device)


def causal_mask(cfg, inputs_embeds, position_ids):
    """Exactly the mask GlmMoeDsaModel.forward builds (allow_is_causal_skip=False for the indexer)."""
    from transformers.masking_utils import create_causal_mask

    return create_causal_mask(
        config=cfg,
        inputs_embeds=inputs_embeds,
        attention_mask=None,
        past_key_values=None,
        position_ids=position_ids,
        allow_is_causal_skip=False,
    )
