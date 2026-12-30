#!/usr/bin/env python3
"""fit_glm53.py -- the GLM-5.3 J-lens fit over the fixed prompt set: one process per GPU, resumable, summable.

Each process takes HALF of the --manifest file (the passages with "gpu" == --half, in "local_idx" order) and, for
every passage, runs the validated per-prompt computation (streamed batch-1 forward over 78 layers,
then ONE streamed backward over layers 77..1 carrying all 6144 cotangent rows, choices pinned, fp32 carry), adding
J_l (l = 0..76) into a running sum. After EVERY prompt it writes, atomically, a checkpoint in jlens.fitting.fit's
format (jacobian_sum, n_done, next_idx, source_layers, target_layer, skip_first) plus provenance keys
(manifest_sha256, half, done_global_idx, done_ids_sha256). A restart resumes from next_idx; jlens' own fit() would
accept the file. The two halves are combined on the CPU by merge_lens.py (JacobianLens.merge of sum/n_done).

Inputs are the manifest's token ids (no re-tokenisation; each passage's ids are re-hashed and checked against the
manifest). Per prompt the driver also reads the head (final norm + lm_head) once after the forward and records the
model's teacher-forced NLL and top-1 accuracy on the passage, as a sanity check that every passage ran coherently.

Manifest format (JSON): {"n_tok": N, "prompts": [{"idx", "gpu" (0 or 1), "local_idx", "category", "ids" (N token
ids), "ids_sha256" (sha256 of the ids as little-endian int32)}, ...]}; fit_selftest.py make_manifest writes one.

Usage (one GPU visible per process; the code never moves tensors between GPUs):
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
    python -m glm53.fit_glm53 --manifest manifest.json --half 0 --stop-after 5
Outputs: <out-dir>/ckpt_half<h>.pt (the running sum), <out-dir>/half<h>/p<global idx>.json (per-prompt record),
<out-dir>/progress_half<h>.jsonl (one line per finished prompt).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root
from glm53 import glm53_backward as gb  # noqa: E402
from glm53 import glm53_reader as gr  # noqa: E402
from glm53 import glm53_stream as gs  # noqa: E402
from glm53.step2_forward import Sampler, nvsmi, proc_status  # noqa: E402

GiB = 1024**3


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ids_sha(ids) -> str:
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def atomic_save(obj, path: str):
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run_prompt(model, cfg, index, ids_list, dev, *, L, dim_batch, carry, threads, jsum, n_done):
    """The validated per-prompt computation (streamed forward, then one streamed backward) on fixed ids. Adds J_l
    into jsum[l] (CPU fp32) layer by layer and returns the per-prompt record (timings, diagnostics). jlens'
    per-prompt diagnostics are computed against the running mean BEFORE this prompt is added (max over layers, as
    jlens.fitting.fit logs them)."""
    H = cfg.hidden_size
    S = len(ids_list)
    ids = torch.tensor([ids_list], device=dev)
    valid = gb.valid_positions(S)
    R: dict = {"n_tokens": S, "n_valid": int(valid.numel())}
    EP = {"start": time.time()}
    R["epoch"] = EP
    jobs = [("embed", index.plan("model.embed_tokens."))]
    jobs += [(("f", i), index.plan(f"model.layers.{i}.")) for i in range(L)]
    jobs.append(("head", index.plan(["model.norm.", "lm_head."])))
    jobs += [(("b", i), index.plan(f"model.layers.{i}.")) for i in range(L - 1, 0, -1)]
    t_all = time.perf_counter()
    st = gr.Streamer(index, jobs, dev, threads=threads, direct=True)
    R["pin_s"] = round(st.pin_s, 2)
    rot = gs.rotary(cfg, dev)
    pos = torch.arange(S, device=dev).unsqueeze(0)
    resid = torch.empty((L + 1, S, H), dtype=torch.bfloat16, device=dev)
    dsa, rout = [None] * L, [None] * L
    ctx, G, topk, t_bwd0 = None, None, None, None
    per_b = []
    fwd_wait = 0.0
    bwd_wait = 0.0
    norms, relch = {}, {}
    t_fwd0 = time.perf_counter()
    EP["forward_start"] = time.time()
    try:
        for _ in range(len(jobs)):
            piece = st.next()
            key = piece.key
            cw = piece.info.get("caller_wait_s", 0.0)
            t0 = time.perf_counter()
            if key == "embed":
                fwd_wait += cw
                gs.assemble_named(model.model.embed_tokens, piece.plan.names, "model.embed_tokens.", piece.get)
                ev = torch.cuda.Event(); ev.record(); st.release(piece, ev)
                with torch.no_grad():
                    h = model.model.embed_tokens(ids)
                ctx = {"mask": gs.causal_mask(cfg, h, pos), "pe": rot(h, pos), "pos": pos}
                resid[0] = h[0]
                model.model.embed_tokens.to_empty(device="meta")
            elif key == "head":
                fwd_wait += cw
                nn_ = [n for n in piece.plan.names if n.startswith("model.norm.")]
                hn_ = [n for n in piece.plan.names if n.startswith("lm_head.")]
                gs.assemble_named(model.model.norm, nn_, "model.norm.", piece.get)
                gs.assemble_named(model.lm_head, hn_, "lm_head.", piece.get)
                ev = torch.cuda.Event(); ev.record(); st.release(piece, ev)
                with torch.no_grad():
                    logits = model.lm_head(model.model.norm(resid[L])).float()
                    tgt = ids[0, 1:]
                    lp = torch.log_softmax(logits[:-1], -1)
                    nll = -lp.gather(1, tgt[:, None])[:, 0]
                    v = valid  # positions 16..S-2: nll[i] scores token i+1 from position i
                    R["teacher_forced"] = {
                        "nll_mean_all": round(float(nll.mean()), 4),
                        "top1_acc_all": round(float((logits[:-1].argmax(-1) == tgt).float().mean()), 4),
                        "nll_mean_valid": round(float(nll[v.to(dev)].mean()), 4)}
                    del logits, lp
                model.model.norm.to_empty(device="meta")
                model.lm_head.to_empty(device="meta")
                t_bwd0 = time.perf_counter()
                EP["backward_start"] = time.time()
                G = gb.init_cotangent(H, S, H, valid, dev, dtype=carry)
            elif key[0] == "f":
                fwd_wait += cw
                k = key[1]
                gs.assemble_layer(model, k, piece.plan.names, piece.get, dev)
                ev = torch.cuda.Event(); ev.record(); st.release(piece, ev)
                out, topk, r = gb.layer_forward_capture(model.model.layers[k], resid[k].unsqueeze(0), ctx,
                                                        prev_topk=topk)
                resid[k + 1] = out[0]
                dsa[k], rout[k] = topk.clone(), r
                torch.cuda.synchronize(dev)
                gs.free_layer(model, k)
                if k == L - 1:
                    R["forward_s"] = round(time.perf_counter() - t_fwd0, 2)
                    R["forward_finite"] = bool(torch.isfinite(resid).all())
                    R["dsa_all_keys_every_layer"] = all(int(d.shape[-1]) == S for d in dsa)
            else:  # backward
                bwd_wait += cw
                k = key[1]
                gs.assemble_layer(model, k, piece.plan.names, piece.get, dev)
                ev = torch.cuda.Event(); ev.record(); st.release(piece, ev)
                t1 = time.perf_counter()
                s = gb.sweep_layer(model.model.layers[k], resid[k].unsqueeze(0), ctx, dsa[k], rout[k], G, dim_batch)
                rows = gb.jlens_rows(G, valid)
                fin = bool(torch.isfinite(rows).all())
                gs.free_layer(model, k)
                l = k - 1
                Jc = rows.cpu()
                del rows
                norms[l] = float(Jc.norm() / math.sqrt(H))
                if n_done > 0:
                    mean = jsum[l] / n_done
                    relch[l] = float((Jc - mean).norm() / ((n_done + 1) * mean.norm()))
                    del mean
                jsum[l] += Jc
                del Jc
                per_b.append({"layer": k, "assemble_s": round(t1 - t0, 3), "recompute_s": round(s["recompute_s"], 3),
                              "vjp_s": round(s["vjp_s"], 3), "caller_wait_s": round(cw, 3),
                              "router_free_mismatch_slots": s.get("router_free_mismatch_slots", 0),
                              "router_slots": s.get("router_slots", 0), "finite": fin})
                if not fin:
                    raise FloatingPointError(f"non-finite J at layer {l}")
                if k == 1:
                    R["backward_s"] = round(time.perf_counter() - t_bwd0, 2)
                    EP["backward_end"] = time.time()
                    del G
                    G = None
                    torch.cuda.empty_cache()
    finally:
        st.close()
    R["total_s"] = round(time.perf_counter() - t_all, 2)
    R["forward_wait_io_s"] = round(fwd_wait, 2)
    R["backward_wait_io_s"] = round(bwd_wait, 2)
    vj = [r["vjp_s"] for r in per_b if r["layer"] >= 3]
    R["moe_vjp_median_s"] = round(float(np.median(vj)), 3) if vj else None
    R["router_free_mismatch_slots_total"] = sum(r["router_free_mismatch_slots"] for r in per_b)
    R["router_slots_total"] = sum(r["router_slots"] for r in per_b)
    R["J_fro_over_sqrt_d"] = {l: round(v, 5) for l, v in sorted(norms.items())}
    R["prompt_norm_max"] = round(max(norms.values()), 5)
    R["mean_rel_change_max"] = round(max(relch.values()), 6) if relch else None
    R["per_backward"] = per_b
    EP["end"] = time.time()
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", type=int, required=True, choices=[0, 1])
    ap.add_argument("--manifest", required=True, help="prompt manifest JSON (format in the module docstring)")
    ap.add_argument("--expect-manifest-sha256", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ckpt", default=gs.CKPT)
    ap.add_argument("--out-dir", default="./out/fit")
    ap.add_argument("--stop-after", type=int, default=None, help="stop once this many of this half's prompts are done")
    ap.add_argument("--dim-batch", type=int, default=128)
    ap.add_argument("--carry", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--n-layers", type=int, default=None, help="truncate the model (tests only)")
    ap.add_argument("--tag", default="", help="suffix for output names (tests)")
    a = ap.parse_args()

    man_sha = sha256_file(a.manifest)
    if a.expect_manifest_sha256 and man_sha != a.expect_manifest_sha256:
        raise SystemExit(f"manifest sha256 {man_sha} != expected {a.expect_manifest_sha256}")
    man = json.load(open(a.manifest, encoding="utf-8"))
    mine = sorted([p for p in man["prompts"] if p["gpu"] == a.half], key=lambda p: p["local_idx"])
    for p in mine:
        if ids_sha(p["ids"]) != p["ids_sha256"] or len(p["ids"]) != man["n_tok"]:
            raise SystemExit(f"passage {p['idx']}: ids do not match their recorded sha256 / length")
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    carry = torch.float32 if a.carry == "fp32" else torch.bfloat16
    os.makedirs(os.path.join(a.out_dir, f"half{a.half}{a.tag}"), exist_ok=True)
    ckpt_path = os.path.join(a.out_dir, f"ckpt_half{a.half}{a.tag}.pt")
    prog_path = os.path.join(a.out_dir, f"progress_half{a.half}{a.tag}.jsonl")

    a.ckpt = gs.require_ckpt(a.ckpt)
    cfg = gs.load_config(a.ckpt, attn_impl="sdpa")
    model = gs.build_skeleton(cfg)
    index = gr.SafetensorsIndex(a.ckpt)
    L = a.n_layers or cfg.num_hidden_layers
    H = cfg.hidden_size
    source_layers, target_layer, skip_first = list(range(L - 1)), L - 1, gb.SKIP_FIRST_N_POSITIONS

    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        for k, want in (("source_layers", source_layers), ("target_layer", target_layer), ("skip_first", skip_first),
                        ("manifest_sha256", man_sha), ("half", a.half)):
            if state.get(k) != want:
                raise SystemExit(f"checkpoint {ckpt_path} has {k}={state.get(k)!r}, not {want!r}; refusing to resume")
        jsum, n_done, next_idx = state["jacobian_sum"], state["n_done"], state["next_idx"]
        done_idx, done_sha = list(state["done_global_idx"]), list(state["done_ids_sha256"])
        if done_idx != [p["idx"] for p in mine[:next_idx]]:
            raise SystemExit("checkpoint's done list does not match this half's manifest order; refusing to resume")
        print(json.dumps({"resumed": ckpt_path, "n_done": n_done, "next_idx": next_idx}), flush=True)
        del state
    else:
        jsum = {l: torch.zeros(H, H, dtype=torch.float32) for l in source_layers}
        n_done, next_idx, done_idx, done_sha = 0, 0, [], []
    stop = len(mine) if a.stop_after is None else min(a.stop_after, len(mine))

    sampler = Sampler(gpu_index=dev.index or 0)
    sampler.start()
    while next_idx < stop:
        p = mine[next_idx]
        print(json.dumps({"start": p["idx"], "local_idx": next_idx, "category": p["category"]}), flush=True)
        R = run_prompt(model, cfg, index, p["ids"], dev, L=L, dim_batch=a.dim_batch, carry=carry,
                       threads=a.threads, jsum=jsum, n_done=n_done)
        n_done += 1
        next_idx += 1
        done_idx.append(p["idx"])
        done_sha.append(p["ids_sha256"])
        t = time.perf_counter()
        atomic_save({"jacobian_sum": jsum, "n_done": n_done, "next_idx": next_idx, "source_layers": source_layers,
                     "target_layer": target_layer, "skip_first": skip_first, "manifest_sha256": man_sha,
                     "half": a.half, "done_global_idx": done_idx, "done_ids_sha256": done_sha,
                     "dim_batch": a.dim_batch, "carry": a.carry}, ckpt_path)
        R["save_s"] = round(time.perf_counter() - t, 2)
        R.update({"global_idx": p["idx"], "local_idx": next_idx - 1, "category": p["category"],
                  "ids_sha256": p["ids_sha256"], "n_done_after": n_done, "manifest_sha256": man_sha,
                  "half": a.half, "dim_batch": a.dim_batch, "carry": a.carry,
                  "mem": {"gpu_max_allocated_GiB": round(torch.cuda.max_memory_allocated(dev) / GiB, 3),
                          "gpu_max_reserved_GiB": round(torch.cuda.max_memory_reserved(dev) / GiB, 3),
                          "nvidia_smi_max_used_MiB_sampled": sampler.max_gpu_used_MiB,
                          "system_min_MemAvailable_GiB_sampled": round(sampler.min_avail, 2), **proc_status()}})
        with open(os.path.join(a.out_dir, f"half{a.half}{a.tag}", f"p{p['idx']:03d}.json"), "w") as f:
            json.dump(R, f, indent=1)
        short = {k: R[k] for k in ("global_idx", "local_idx", "category", "n_done_after", "total_s", "forward_s",
                                   "backward_s", "save_s", "forward_wait_io_s", "moe_vjp_median_s",
                                   "prompt_norm_max", "mean_rel_change_max", "teacher_forced",
                                   "router_free_mismatch_slots_total")}
        short["epoch_end"] = round(time.time(), 1)
        short["VmHWM_GiB"] = R["mem"].get("VmHWM_GiB")
        with open(prog_path, "a") as f:
            f.write(json.dumps(short) + "\n")
        print(json.dumps(short), flush=True)
    sampler.stop.set()
    print(json.dumps({"done": True, "half": a.half, "n_done": n_done, "next_idx": next_idx, "of": len(mine),
                      "ckpt": ckpt_path, "nvidia_smi_end": nvsmi()}), flush=True)


if __name__ == "__main__":
    main()
