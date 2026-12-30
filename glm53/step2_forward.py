#!/usr/bin/env python3
"""step2_forward.py -- GLM-5.3 J-lens step 2: a layer-streamed forward pass on one GPU.

Holds the residual stream for one short prompt (32 tokens) on the GPU and, for the embedding, each of
the 78 decoder layers and the head (final norm + lm_head) in turn: reads its FP8 weights from
local NVMe (glm53_reader.Streamer: background reader thread, pinned double buffer, O_DIRECT preads,
a second thread uploading to the GPU), dequantises them to bf16 on the GPU (glm53_stream), runs it,
and frees it. The read of layer i+2 and the upload of layer i+1 overlap the work on layer i.

Saves, under --out-dir:
  fwd_<tag>.safetensors   input_ids [S] int64; resid [L+1, S, H] bf16 (resid[0] = embeddings,
                          resid[l+1] = output of decoder layer l); final_norm [S, H] bf16;
                          logits [S, V] bf16 (lm_head on final_norm, as transformers computes them)
  fwd_<tag>.json          per-piece timings (read / H2D / dequant / compute / waits), memory peaks,
                          per-layer residual statistics, top-10 next tokens at every position.

Modes:
  default             the streamed forward above
  --check-layer L     reader self-test: assemble layer L from the streamed raw bytes AND from
                      safetensors get_tensor (step 1's path) and require every parameter to be
                      bit-identical; then exit (no forward)

Notes on what is computed: weights are the FP8 checkpoint dequantised to bf16 (no FP8
activation quantisation); attention is transformers' SDPA path with the DSA top-k mask (at S <= 2048
the indexer selects every key, so this is dense causal MLA); MoE experts run through transformers'
grouped_mm implementation.

Usage: GLM53_CKPT=/path/to/GLM-5.3 python -m glm53.step2_forward --out-dir out/fwd --tag main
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
from glm53 import glm53_reader as gr  # noqa: E402
from glm53 import glm53_stream as gs  # noqa: E402

# "[gMASK]<sop>" is GLM's document start (the chat template opens with it; the tokenizer has no BOS).
# Exactly 32 tokens; it ends mid-fact, so the last position should predict " Jupiter".
PROMPT = ("[gMASK]<sop>The capital of France is Paris. The capital of Japan is Tokyo. The chemical symbol "
          "for gold is Au. The largest planet in the solar system is")
N_TOK = 32
GiB = 1024**3


def nvsmi():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip().splitlines()
    except Exception as e:  # recorded, not swallowed
        return [f"nvidia-smi failed: {e!r}"]


def proc_status(keys=("VmHWM", "VmRSS")):
    out = {}
    for line in open("/proc/self/status"):
        k = line.split(":")[0]
        if k in keys:
            out[k + "_GiB"] = round(int(line.split()[1]) * 1024 / GiB, 3)
    return out


def mem_available_GiB():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024 / GiB
    return float("nan")


class Sampler(threading.Thread):
    """Samples system MemAvailable and nvidia-smi memory every `period` s (minimum / maximum kept)."""

    def __init__(self, period=2.0, gpu_index=0):
        super().__init__(daemon=True)
        self.period, self.gpu_index = period, gpu_index
        self.min_avail = float("inf")
        self.max_gpu_used_MiB = 0
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            self.min_avail = min(self.min_avail, mem_available_GiB())
            for line in nvsmi():
                parts = [p.strip() for p in line.split(",")]
                if parts and parts[0] == str(self.gpu_index):
                    try:
                        self.max_gpu_used_MiB = max(self.max_gpu_used_MiB, int(parts[1].split()[0]))
                    except (ValueError, IndexError):
                        pass
            self.stop.wait(self.period)


def tokenize(tok, text, n):
    ids = tok(text, add_special_tokens=False).input_ids
    if len(ids) < n:
        raise SystemExit(f"prompt has {len(ids)} tokens, need {n}")
    if len(ids) > n:
        print(f"prompt has {len(ids)} tokens; using the first {n}", flush=True)
    return ids[:n]


def jobs_for(index, n_layers):
    jobs = [("embed", index.plan("model.embed_tokens."))]
    jobs += [(i, index.plan(f"model.layers.{i}.")) for i in range(n_layers)]
    jobs.append(("head", index.plan(["model.norm.", "lm_head."])))
    return jobs


def check_layer(a, cfg, model, index, dev):
    """Bit-identity of the streamed-raw-bytes assembly vs step 1's safetensors path, for one layer."""
    L = a.check_layer
    R = {"layer": L}
    st = gr.Streamer(index, [(L, index.plan(f"model.layers.{L}."))], dev, threads=a.threads,
                     direct=not a.no_direct)
    piece = st.next()
    R["stream_info"] = piece.info
    t = time.perf_counter()
    gs.assemble_layer(model, L, piece.plan.names, piece.get, dev)
    R["stream_assemble_s"] = time.perf_counter() - t
    st.release(piece)
    st.close()
    layer = model.model.layers[L]
    a_sd = {k: v.detach().clone() for k, v in layer.state_dict().items()}
    gs.free_layer(model, L)
    torch.cuda.empty_cache()
    ck = gs.Checkpoint(a.ckpt)
    t = time.perf_counter()
    gs.load_layer(model, ck, L, dev)
    R["safetensors_load_s"] = time.perf_counter() - t
    b_sd = layer.state_dict()
    diffs = {}
    for k in sorted(set(a_sd) | set(b_sd)):
        if k not in a_sd or k not in b_sd:
            diffs[k] = "missing on one side"
        elif a_sd[k].dtype != b_sd[k].dtype or a_sd[k].shape != b_sd[k].shape:
            diffs[k] = f"{a_sd[k].dtype}{tuple(a_sd[k].shape)} vs {b_sd[k].dtype}{tuple(b_sd[k].shape)}"
        elif not torch.equal(a_sd[k], b_sd[k]):
            diffs[k] = float((a_sd[k].float() - b_sd[k].float()).abs().max())
    R["n_tensors"] = len(a_sd)
    R["n_elements"] = sum(v.numel() for v in a_sd.values())
    R["diffs"] = diffs
    R["bit_identical"] = not diffs
    gs.free_layer(model, L)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ckpt", default=gs.CKPT)
    ap.add_argument("--out-dir", default="./out/fwd")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--n-layers", type=int, default=None, help="truncate to the first N decoder layers (tests)")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--n-tok", type=int, default=N_TOK)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--no-direct", action="store_true", help="buffered reads instead of O_DIRECT")
    ap.add_argument("--check-layer", type=int, default=None)
    a = ap.parse_args()
    a.ckpt = gs.require_ckpt(a.ckpt)
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    os.makedirs(a.out_dir, exist_ok=True)
    R: dict = {"args": vars(a), "nvidia_smi_before": nvsmi(), "mem_available_before_GiB": mem_available_GiB()}
    t_all = time.perf_counter()

    t = time.perf_counter()
    cfg = gs.load_config(a.ckpt, attn_impl="sdpa")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = gs.build_skeleton(cfg)
    index = gr.SafetensorsIndex(a.ckpt)
    R["setup_s"] = round(time.perf_counter() - t, 2)
    R["experts_impl"] = getattr(cfg, "_experts_implementation", None)
    R["attn_impl"] = cfg._attn_implementation

    if a.check_layer is not None:
        R["check_layer"] = check_layer(a, cfg, model, index, dev)
        out = os.path.join(a.out_dir, f"check_layer{a.check_layer}.json")
        json.dump(R, open(out, "w"), indent=1)
        print(json.dumps(R["check_layer"], indent=1), flush=True)
        sys.exit(0 if R["check_layer"]["bit_identical"] else 1)

    n_layers = a.n_layers or cfg.num_hidden_layers
    ids_list = tokenize(tok, a.prompt, a.n_tok)
    S, H = len(ids_list), cfg.hidden_size
    ids = torch.tensor([ids_list], device=dev)
    R["input"] = {"prompt": a.prompt, "n_tokens": S, "ids": ids_list,
                  "tokens": [tok.decode([i]) for i in ids_list]}
    jobs = jobs_for(index, n_layers)
    R["plan"] = {"pieces": len(jobs), "read_bytes_total": sum(p.buf_bytes for _, p in jobs),
                 "payload_bytes_total": sum(p.payload_bytes for _, p in jobs),
                 "spans_total": sum(len(p.spans) for _, p in jobs),
                 "max_piece_bytes": max(p.buf_bytes for _, p in jobs)}
    print("plan", R["plan"], flush=True)

    sampler = Sampler(gpu_index=dev.index or 0)
    sampler.start()
    torch.cuda.reset_peak_memory_stats(dev)
    t = time.perf_counter()
    st = gr.Streamer(index, jobs, dev, threads=a.threads, direct=not a.no_direct)
    R["streamer_init_s"] = round(time.perf_counter() - t, 2)
    R["pinned_alloc_s"] = round(st.pin_s, 2)
    pinned_GiB = round(len(st.pinned) * st.cap / GiB, 3)
    gpu_raw_GiB = round(len(st.gpu) * st.cap / GiB, 3)
    R["direct_io"] = st.direct
    rot = gs.rotary(cfg, dev)
    pos = torch.arange(S, device=dev).unsqueeze(0)

    resid = torch.empty((n_layers + 1, S, H), dtype=torch.bfloat16)
    per = []
    h = topk = mask = pe = final_norm = logits = None
    t_stream0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(len(jobs)):
            piece = st.next()
            k = piece.key
            rec = {"piece": k, "read_GB": round(piece.plan.buf_bytes / 1e9, 4)}
            rec.update({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in piece.info.items()
                        if not kk.endswith("_t_end")})
            t0 = time.perf_counter()
            if k == "embed":
                gs.assemble_named(model.model.embed_tokens, piece.plan.names, "model.embed_tokens.", piece.get)
                t1 = time.perf_counter()
                ev = torch.cuda.Event()
                ev.record()
                st.release(piece, ev)
                h = model.model.embed_tokens(ids)
                mask = gs.causal_mask(cfg, h, pos)
                pe = rot(h, pos)
                torch.cuda.current_stream(dev).synchronize()
                t2 = time.perf_counter()
                model.model.embed_tokens.to_empty(device="meta")
                resid[0] = h[0].cpu()
            elif k == "head":
                norm_names = [n for n in piece.plan.names if n.startswith("model.norm.")]
                head_names = [n for n in piece.plan.names if n.startswith("lm_head.")]
                gs.assemble_named(model.model.norm, norm_names, "model.norm.", piece.get)
                gs.assemble_named(model.lm_head, head_names, "lm_head.", piece.get)
                t1 = time.perf_counter()
                ev = torch.cuda.Event()
                ev.record()
                st.release(piece, ev)
                final_norm = model.model.norm(h)
                logits = model.lm_head(final_norm)
                torch.cuda.current_stream(dev).synchronize()
                t2 = time.perf_counter()
                model.model.norm.to_empty(device="meta")
                model.lm_head.to_empty(device="meta")
            else:
                info = gs.assemble_layer(model, k, piece.plan.names, piece.get, dev)
                t1 = time.perf_counter()
                ev = torch.cuda.Event()
                ev.record()
                st.release(piece, ev)
                h, topk = model.model.layers[k](
                    h, attention_mask=mask, position_embeddings=pe, position_ids=pos, past_key_values=None,
                    use_cache=False, prev_topk_indices=topk)
                torch.cuda.current_stream(dev).synchronize()
                t2 = time.perf_counter()
                gs.free_layer(model, k)
                resid[k + 1] = h[0].cpu()
                hf = h[0].float()
                rec.update({"param_GiB": round(info["param_bytes"] / GiB, 3),
                            "resid_rms": float(hf.pow(2).mean().sqrt()),
                            "resid_absmax": float(hf.abs().max()),
                            "resid_rms_tok0": float(hf[0].pow(2).mean().sqrt()),
                            "resid_rms_rest": float(hf[1:].pow(2).mean().sqrt()),
                            "finite": bool(torch.isfinite(h).all())})
            t3 = time.perf_counter()
            rec.update({"assemble_s": round(t1 - t0, 4), "compute_s": round(t2 - t1, 4),
                        "free_s": round(t3 - t2, 4), "t_since_start": round(t3 - t_stream0, 2),
                        "gpu_alloc_GiB": round(torch.cuda.memory_allocated(dev) / GiB, 3)})
            per.append(rec)
            if isinstance(k, int) and (k % 10 == 0 or k == n_layers - 1):
                print(json.dumps(rec), flush=True)
                if k == 40:
                    R["nvidia_smi_layer40"] = nvsmi()
    torch.cuda.synchronize(dev)
    R["stream_total_s"] = round(time.perf_counter() - t_stream0, 2)
    st.close()
    sampler.stop.set()
    sampler.join()

    # ---- results
    R["per_piece"] = per
    layers = [r for r in per if isinstance(r["piece"], int)]
    R["summary"] = {
        "n_layers": n_layers,
        "read_s_sum": round(sum(r["read_s"] for r in per), 2),
        "read_GB_sum": round(sum(r["read_GB"] for r in per), 2),
        "read_GBps_effective": round(sum(r["read_GB"] for r in per) / max(1e-9, sum(r["read_s"] for r in per)), 2),
        "h2d_s_sum": round(sum(r["h2d_s"] for r in per), 2),
        "assemble_s_sum": round(sum(r["assemble_s"] for r in per), 2),
        "compute_s_sum": round(sum(r["compute_s"] for r in per), 3),
        "caller_wait_s_sum": round(sum(r["caller_wait_s"] for r in per), 2),
        "moe_layer_read_s_median": sorted(r["read_s"] for r in layers if r["piece"] >= 3)[
            len([r for r in layers if r["piece"] >= 3]) // 2] if n_layers > 3 else None,
        "moe_layer_assemble_s_median": sorted(r["assemble_s"] for r in layers if r["piece"] >= 3)[
            len([r for r in layers if r["piece"] >= 3]) // 2] if n_layers > 3 else None,
        "moe_layer_compute_s_median": sorted(r["compute_s"] for r in layers if r["piece"] >= 3)[
            len([r for r in layers if r["piece"] >= 3]) // 2] if n_layers > 3 else None,
        "all_finite": all(r.get("finite", True) for r in per) and bool(torch.isfinite(logits).all()),
    }
    R["mem"] = {
        "gpu_max_allocated_GiB": round(torch.cuda.max_memory_allocated(dev) / GiB, 3),
        "gpu_max_reserved_GiB": round(torch.cuda.max_memory_reserved(dev) / GiB, 3),
        "nvidia_smi_max_used_MiB_sampled": sampler.max_gpu_used_MiB,
        "pinned_host_GiB": pinned_GiB,
        "gpu_raw_buffers_GiB": gpu_raw_GiB,
        "system_min_MemAvailable_GiB_sampled": round(sampler.min_avail, 2),
        **proc_status(),
    }

    lf = logits[0].float()
    top = lf.topk(10, dim=-1)
    preds = []
    for p in range(S):
        preds.append({
            "pos": p, "token": R["input"]["tokens"][p],
            "next_actual": R["input"]["tokens"][p + 1] if p + 1 < S else None,
            "top10": [tok.decode([i]) for i in top.indices[p].tolist()],
            "top10_logit": [round(x, 3) for x in top.values[p].tolist()],
        })
    R["predictions"] = preds
    nxt = torch.tensor(ids_list[1:], device=dev)
    R["teacher_forced_top1_acc"] = float((lf[:-1].argmax(-1) == nxt).float().mean())
    R["teacher_forced_nll_mean"] = float(torch.nn.functional.cross_entropy(lf[:-1], nxt))
    R["final_prediction_top5"] = preds[-1]["top10"][:5]

    from safetensors.torch import save_file

    fout = os.path.join(a.out_dir, f"fwd_{a.tag}.safetensors")
    save_file({"input_ids": torch.tensor(ids_list, dtype=torch.int64), "resid": resid.contiguous(),
               "final_norm": final_norm[0].cpu().contiguous(), "logits": logits[0].cpu().contiguous()},
              fout, metadata={"prompt": a.prompt, "tag": a.tag, "n_layers": str(n_layers),
                              "resid_index": "0=embeddings, l+1=output of decoder layer l",
                              "dtype_note": "bf16-dequantised FP8 weights; logits bf16 as transformers"})
    R["out_file"] = fout
    R["total_s"] = round(time.perf_counter() - t_all, 2)
    R["nvidia_smi_end"] = nvsmi()
    jout = os.path.join(a.out_dir, f"fwd_{a.tag}.json")
    json.dump(R, open(jout, "w"), indent=1)
    print(json.dumps({k: R[k] for k in ("summary", "mem", "stream_total_s", "total_s", "teacher_forced_top1_acc",
                                        "teacher_forced_nll_mean", "final_prediction_top5")}, indent=1), flush=True)
    for p in preds:
        print(p["pos"], repr(p["token"]), "->", repr(p["next_actual"]), "| top3", p["top10"][:3], flush=True)
    sys.exit(0 if R["summary"]["all_finite"] else 1)


if __name__ == "__main__":
    main()
