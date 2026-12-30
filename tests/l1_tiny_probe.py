#!/usr/bin/env python3
"""l1_tiny_probe.py -- Kimi-K3 lens gate L1, step 0: can a TINY random KimiLinear model, built from the
snapshot's own modelling code, run forward AND backward in float32 on one GPU? The L1 gate (streamed estimator ==
autograd, bit-close) is only meaningful in fp32, and KDA uses flash-linear-attention kernels whose fp32 backward is not
known to work. This probe answers that before the gate is written.

Tiny config = the real text config with every size scaled down: d 64, 7 layers, attention-residual block size 2 (so the
prefix is pushed into the blocks at layers 0, 2, 4, 6 and the state crosses several boundaries), MLA at 1-based layers
2 and 5 (0-based 1 and 4), KDA elsewhere, latent MoE 8 experts / 2 per token / 1 shared, dense MLP at layer 0 (as the
real model: first_k_dense_replace 1). Random init (config.initializer_range), seed 20261018.

Prints one JSON object: build ok, forward finite, backward finite, grad norms on the embedding output and on every
layer's input state (prefix and blocks), the dtype each layer actually ran in, and any exception text.
Needs a CUDA GPU, KIMI_K3_CKPT (only the snapshot's config and modelling code are read, no weights) and
flash-linear-attention:  KIMI_K3_CKPT=/path/to/Kimi-K3 python tests/l1_tiny_probe.py
"""
import copy
import json
import os
import sys
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root
from kimi_k3 import kimi_stream as K  # noqa: E402


def tiny_config(tc):
    t = copy.deepcopy(tc)
    over = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=7, attn_res_block_size=2,
                num_attention_heads=4, num_key_value_heads=4, q_lora_rank=32, kv_lora_rank=16, qk_nope_head_dim=8,
                qk_rope_head_dim=8, v_head_dim=8, moe_intermediate_size=32, routed_expert_hidden_size=32,
                num_experts=8, num_experts_per_token=2, num_shared_experts=1, vocab_size=64, pad_token_id=0,
                bos_token_id=1, eos_token_id=2, first_k_dense_replace=1, num_expert_group=1, topk_group=1)
    for k, v in over.items():
        setattr(t, k, v)
    la = dict(t.linear_attn_config)
    la.update(full_attn_layers=[2, 5], kda_layers=[1, 3, 4, 6, 7], num_heads=4, head_dim=16)
    t.linear_attn_config = la
    # quantization_config is left as is: it is read only by from_pretrained, never called here (kimi_stream.build_skeleton)
    t._attn_implementation = "eager"
    return t


def main():
    out = {"stage": "build"}
    try:
        torch.manual_seed(20261018)
        dev = torch.device("cuda:0")
        tc = tiny_config(K.load_text_config())
        model = K.model_class()(tc)
        model.config._attn_implementation = "eager"
        model = model.to(dev, torch.float32).eval()
        mm = model.model
        out.update(n_params=sum(p.numel() for p in model.parameters()),
                   kinds=["KDA" if l.is_linear_attn else "MLA" for l in mm.layers])
        out["stage"] = "forward"
        T = 9
        ids = torch.randint(3, tc.vocab_size, (1, T), device=dev)
        from transformers.masking_utils import create_causal_mask
        h = mm.embed_tokens(ids).detach().requires_grad_(True)
        pos = torch.arange(T, device=dev)
        mask = create_causal_mask(config=model.config, input_embeds=h, attention_mask=None, cache_position=pos,
                                  past_key_values=None, position_ids=pos.unsqueeze(0))
        br = h.new_zeros(T, 0, h.shape[-1])
        states, x = [], h
        for L, layer in enumerate(mm.layers):
            x_in = x.detach().requires_grad_(True)
            br_in = br.detach().requires_grad_(True)
            states.append((x_in, br_in))
            x, br = layer(x_in, attention_mask=None if layer.is_linear_attn else mask, position_ids=pos.unsqueeze(0),
                          past_key_values=None, cache_position=pos, block_residual=br_in)
            states[-1] = (x_in, br_in, x.dtype, tuple(br.shape))
        y = mm._apply_output_attn_res(x, br)
        out["y_finite"] = bool(torch.isfinite(y).all())
        out["y_dtype"] = str(y.dtype)
        out["stage"] = "backward"
        # Only the LAST layer's graph is connected to y here (each layer input was detached), so this checks that
        # every layer kind can run backward on its own; a full chain is the gate's job.
        y.sum().backward()
        out["backward_ok_last_layer"] = True
        out["stage"] = "per-layer backward"
        per = []
        for L, layer in enumerate(mm.layers):
            x_in, br_in = states[L][0], states[L][1]
            x_in.grad = None
            if br_in.grad is not None:
                br_in.grad = None
            xo, bro = layer(x_in, attention_mask=None if layer.is_linear_attn else mask, position_ids=pos.unsqueeze(0),
                            past_key_values=None, cache_position=pos, block_residual=br_in)
            (xo.sum() + bro.sum()).backward()
            per.append({"L": L, "kind": out["kinds"][L], "out_dtype": str(xo.dtype), "blocks_in": int(br_in.shape[1]),
                        "blocks_out": int(bro.shape[1]),
                        "g_prefix": round(float(x_in.grad.norm()), 6) if x_in.grad is not None else None,
                        "g_blocks": (round(float(br_in.grad.norm()), 6) if br_in.grad is not None else None),
                        "finite": bool(x_in.grad is not None and torch.isfinite(x_in.grad).all())})
        out["per_layer"] = per
        out["stage"] = "done"
    except Exception as e:  # noqa: BLE001 -- the probe reports where and why it stopped
        out["error"] = f"{type(e).__name__}: {e}"
        out["trace"] = traceback.format_exc()[-1500:]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
