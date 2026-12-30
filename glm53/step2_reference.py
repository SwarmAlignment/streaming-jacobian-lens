#!/usr/bin/env python3
"""step2_reference.py -- GLM-5.3 J-lens step 2 reference: the same prompt through transformers' OWN
loader and forward, as an independent check on step2_forward.py's streamed pass.

What is independent of step2_forward.py:
  * weight loading: transformers' from_pretrained with FineGrainedFP8Config(dequantize=True), so its
    own checkpoint-key mapping, its own expert packing (conversion_mapping for glm_moe_dsa) and its
    own FP8 dequantiser (Fp8Dequantize). No weight-loading code of ours runs: step2_forward is
    imported only for the prompt and the small memory/nvidia-smi helpers.
  * placement: accelerate dispatch over GPU 0, CPU RAM and disk (--offload-dir, DELETED at the end
    unless --keep-offload), with its hooks moving weights to the execution device per module.
    Run it with CUDA_VISIBLE_DEVICES=0: on the machine this was measured on, GPU-to-GPU copies were
    silently dropped (the IOMMU blocked peer DMA while CUDA reported peer access as available), so a
    map that spanned both GPUs computed garbage (measured 2026-10-09).
  * kernels: attn_implementation="eager" (step2_forward uses sdpa) and experts_implementation="eager"
    (the per-expert loop; step2_forward uses grouped_mm).
What is shared: the model definition (transformers' modeling_glm_moe_dsa), the checkpoint bytes,
the tokenizer and the prompt (imported from step2_forward so the ids are the same by construction).

One patch, recorded in the output: transformers 5.19's Fp8Dequantize._dequantize_one derives the block
size from the scale grid and refuses kv_a_proj_with_mqa ([576, 6144] with a [5, 48] grid: 576 rows are
4.5 blocks of 128). The wrapper pads such a weight with zero bytes up to whole 128x128 blocks, calls
the ORIGINAL transformers function and crops the result. Divisible shapes go straight through.

Captures with forward hooks: the embedding output, every decoder layer's output, the final norm
output and the logits, saved in the same layout as step2_forward (resid [L+1, S, H] etc.).

Usage (GLM53_CKPT set to the local checkpoint directory):
  CUDA_VISIBLE_DEVICES=0 python -m glm53.step2_reference --n-layers 5 --map test5 --tag ref_trunc5  # placement test
  CUDA_VISIBLE_DEVICES=0 python -m glm53.step2_reference --map full --tag ref_main                    # all 78 layers
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root
from glm53.glm53_stream import require_ckpt  # noqa: E402
from glm53.step2_forward import PROMPT, N_TOK, GiB, nvsmi, proc_status, mem_available_GiB  # noqa: E402

CKPT = os.environ.get("GLM53_CKPT")  # local GLM-5.3 checkpoint directory; no default


def patch_ragged_dequant(block=(128, 128)):
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize

    orig = Fp8Dequantize._dequantize_one
    calls = {"ragged": 0, "passthrough": 0, "ragged_shapes": []}

    def patched(self, quantized, scales, output_dtype=None):
        # (the loader may hand the FP8 weight over already cast to bf16, which is exact for e4m3)
        if quantized.dim() >= 2 and scales.dim() >= 2 and quantized.dtype != torch.int8 \
                and quantized.is_floating_point():
            rows, cols = quantized.shape[-2:]
            sr, sc = scales.shape[-2:]
            if rows % sr or cols % sc:
                br, bc = block
                if -(-rows // br) != sr or -(-cols // bc) != sc:
                    raise ValueError(f"ragged FP8 weight {tuple(quantized.shape)} does not fit grid {tuple(scales.shape)}")
                shape = (*quantized.shape[:-2], sr * br, sc * bc)
                if quantized.element_size() == 1:  # float8: fill through a uint8 view
                    padded = torch.zeros(shape, dtype=torch.uint8, device=quantized.device)
                    padded[..., :rows, :cols] = quantized.view(torch.uint8)
                    padded = padded.view(quantized.dtype)
                else:
                    padded = torch.zeros(shape, dtype=quantized.dtype, device=quantized.device)
                    padded[..., :rows, :cols] = quantized
                calls["ragged"] += 1
                if len(calls["ragged_shapes"]) < 4:
                    calls["ragged_shapes"].append([list(quantized.shape), str(quantized.dtype), list(scales.shape)])
                out = orig(self, padded, scales, output_dtype)
                return out[..., :rows, :cols].contiguous()
        calls["passthrough_dtypes"] = sorted(set(calls.get("passthrough_dtypes", [])) | {str(quantized.dtype)})
        calls["passthrough"] += 1
        return orig(self, quantized, scales, output_dtype)

    Fp8Dequantize._dequantize_one = patched
    return calls


def build_map(kind: str, n_layers: int, gpu0_moe: int, gpu1_moe: int, cpu_moe: int) -> dict:
    if kind == "test5":
        if n_layers != 5:
            raise SystemExit("--map test5 needs --n-layers 5")
        # one of each placement for dense and MoE layers, and a head read straight off the checkpoint
        return {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.layers.0": 0,
                "model.layers.1": "cpu", "model.layers.2": "disk", "model.layers.3": 0,
                "model.layers.4": "disk", "model.norm": "cpu", "lm_head": "disk"}
    dm = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 0, "lm_head": 0}
    plan = [0] * 3 + [0] * gpu0_moe + [1] * gpu1_moe + ["cpu"] * cpu_moe
    for i in range(n_layers):
        dm[f"model.layers.{i}"] = plan[i] if i < len(plan) else "disk"
    return dm


class Sampler(threading.Thread):
    def __init__(self, period=5.0):
        super().__init__(daemon=True)
        self.period = period
        self.min_avail = float("inf")
        self.max_gpu = {}
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            self.min_avail = min(self.min_avail, mem_available_GiB())
            for line in nvsmi():
                parts = [p.strip() for p in line.split(",")]
                try:
                    self.max_gpu[parts[0]] = max(self.max_gpu.get(parts[0], 0), int(parts[1].split()[0]))
                except (ValueError, IndexError):
                    pass
            self.stop.wait(self.period)


def du_bytes(path):
    try:
        return int(subprocess.run(["du", "-sb", path], capture_output=True, text=True).stdout.split()[0])
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--map", choices=["test5", "full"], default="full")
    ap.add_argument("--gpu0-moe", type=int, default=3, help="MoE layers kept on GPU 0 (after dense 0-2)")
    ap.add_argument("--gpu1-moe", type=int, default=0,
                    help="MoE layers on GPU 1. Keep 0 where GPU-to-GPU copies are unreliable (an IOMMU blocking "
                         "peer DMA dropped them silently on the machine this was measured on, 2026-10-09)")
    ap.add_argument("--cpu-moe", type=int, default=6)
    ap.add_argument("--offload-dir", default="./out/offload/glm53-ref",
                    help="accelerate's disk offload folder (about 1.3 TB for the full model); deleted at the end "
                         "unless --keep-offload")
    ap.add_argument("--out-dir", default="./out/fwd")
    ap.add_argument("--tag", default="ref_main")
    ap.add_argument("--keep-offload", action="store_true")
    a = ap.parse_args()
    a.ckpt = require_ckpt(a.ckpt)
    os.makedirs(a.out_dir, exist_ok=True)
    R: dict = {"args": vars(a), "nvidia_smi_before": nvsmi(), "mem_available_before_GiB": mem_available_GiB()}
    t_all = time.perf_counter()

    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, FineGrainedFP8Config

    R["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__}
    R["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    R["visible_gpus"] = torch.cuda.device_count()
    if a.gpu1_moe and torch.cuda.device_count() < 2:
        raise SystemExit("--gpu1-moe needs two visible GPUs")
    calls = patch_ragged_dequant()
    cfg = AutoConfig.from_pretrained(a.ckpt)
    n_layers = a.n_layers or cfg.num_hidden_layers
    cfg.num_hidden_layers = n_layers
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    ids_list = tok(PROMPT, add_special_tokens=False).input_ids[:N_TOK]
    dm = build_map(a.map, n_layers, a.gpu0_moe, a.gpu1_moe, a.cpu_moe)
    R["device_map_counts"] = {str(v): sum(1 for x in dm.values() if x == v) for v in set(dm.values())}
    R["device_map"] = {k: str(v) for k, v in dm.items()}
    print("device map counts", R["device_map_counts"], flush=True)

    sampler = Sampler()
    sampler.start()
    t = time.perf_counter()
    qc = FineGrainedFP8Config(weight_block_size=[128, 128], dequantize=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.ckpt, config=cfg, dtype=torch.bfloat16, device_map=dm, offload_folder=a.offload_dir,
        quantization_config=qc, attn_implementation="eager", experts_implementation="eager")
    model.eval()
    R["load_s"] = round(time.perf_counter() - t, 1)
    R["dequant_calls"] = calls
    R["offload_dir_bytes"] = du_bytes(a.offload_dir)
    R["mem_after_load"] = {f"gpu{d}_alloc_GiB": round(torch.cuda.memory_allocated(d) / GiB, 3)
                           for d in range(torch.cuda.device_count())}
    R["mem_after_load"].update({**proc_status(), "nvidia_smi": nvsmi()})
    R["attn_impl"] = model.config._attn_implementation
    R["experts_impl"] = getattr(model.config, "_experts_implementation", None)
    R["hf_device_map_counts"] = {}
    for v in getattr(model, "hf_device_map", {}).values():
        R["hf_device_map_counts"][str(v)] = R["hf_device_map_counts"].get(str(v), 0) + 1
    print("loaded", {k: R[k] for k in ("load_s", "dequant_calls", "offload_dir_bytes", "attn_impl", "experts_impl")},
          flush=True)
    json.dump(R, open(os.path.join(a.out_dir, f"fwd_{a.tag}.partial.json"), "w"), indent=1, default=str)

    # weights that are NOT bf16 / fp32 after loading would mean something was left quantized
    odd = sorted({str(p.dtype) for p in model.parameters()} - {"torch.bfloat16", "torch.float32"})
    R["param_dtypes_unexpected"] = odd

    cap = {}
    times = {}

    def keep(name):
        def hook(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            cap[name] = o[0].detach().to("cpu", torch.bfloat16 if o.dtype == torch.bfloat16 else o.dtype)
            times[name] = time.perf_counter()
        return hook

    hs = [model.model.embed_tokens.register_forward_hook(keep("embed"))]
    for i, layer in enumerate(model.model.layers):
        hs.append(layer.register_forward_hook(keep(i)))
    hs.append(model.model.norm.register_forward_hook(keep("norm")))
    ids = torch.tensor([ids_list], device="cuda:0")
    t = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    for d in range(torch.cuda.device_count()):
        torch.cuda.synchronize(d)
    R["forward_s"] = round(time.perf_counter() - t, 1)
    for h in hs:
        h.remove()
    lt = sorted((v, k) for k, v in times.items())
    R["layer_done_at_s"] = {str(k): round(v - t, 2) for v, k in lt}
    logits = out.logits[0].detach().cpu()
    resid = torch.stack([cap["embed"]] + [cap[i] for i in range(n_layers)]).to(torch.bfloat16)
    from safetensors.torch import save_file

    fout = os.path.join(a.out_dir, f"fwd_{a.tag}.safetensors")
    save_file({"input_ids": torch.tensor(ids_list, dtype=torch.int64), "resid": resid.contiguous(),
               "final_norm": cap["norm"].to(torch.bfloat16).contiguous(), "logits": logits.contiguous()},
              fout, metadata={"prompt": PROMPT, "tag": a.tag, "n_layers": str(n_layers),
                              "path": "transformers from_pretrained(dequantize=True)+accelerate, eager attn+experts"})
    R["out_file"] = fout
    R["logits_dtype"] = str(logits.dtype)
    R["all_finite"] = bool(torch.isfinite(logits).all()) and bool(torch.isfinite(resid).all())
    top = logits.float().topk(5, dim=-1)
    R["top5_last"] = [tok.decode([i]) for i in top.indices[-1].tolist()]
    sampler.stop.set()
    sampler.join()
    R["mem"] = {"system_min_MemAvailable_GiB_sampled": round(sampler.min_avail, 2),
                "nvidia_smi_max_used_MiB_sampled": sampler.max_gpu,
                **{f"gpu{d}_max_alloc_GiB": round(torch.cuda.max_memory_allocated(d) / GiB, 3)
                   for d in range(torch.cuda.device_count())}, **proc_status()}
    R["total_s"] = round(time.perf_counter() - t_all, 1)
    del model, out
    if not a.keep_offload and os.path.isdir(a.offload_dir):
        import shutil

        shutil.rmtree(a.offload_dir)
        R["offload_removed"] = True
    json.dump(R, open(os.path.join(a.out_dir, f"fwd_{a.tag}.json"), "w"), indent=1, default=str)
    print(json.dumps({k: R[k] for k in ("load_s", "forward_s", "total_s", "mem", "top5_last", "all_finite",
                                        "param_dtypes_unexpected", "dequant_calls")}, indent=1, default=str),
          flush=True)
    sys.exit(0 if R["all_finite"] and not odd else 1)


if __name__ == "__main__":
    main()
