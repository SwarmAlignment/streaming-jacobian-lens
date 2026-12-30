#!/usr/bin/env python3
"""l2_one_prompt.py -- Kimi-K3 lens, stage L2: the lens for ONE real prompt, streamed, on one GPU.

Lens (the residual-state definition in the README; validated by the tiny-model gate tests/l1_gate.py): the state
entering layer l is S_l = (prefix [S,d], blocks [S,nb,d]); the output is y = _apply_output_attn_res(prefix_last, blocks_last) (before the final norm). For output coordinate i the
cotangent is e_i at every VALID target position (positions 16..S-2, jlens / GLM-5.3 convention); the gradient on each
state vector is averaged over the same valid SOURCE positions. J_l = J_prefix_l + sum_m J_block_l[m]; per-block
Frobenius norms are kept (the full per-block matrices would be ~170 GB per prompt).

Why streamed this way: every prompt is up to 128 tokens, so the carried cotangent state is up to
9 x [7168 rows, 128, 7168] = 220 GiB fp32 at the top, on one 96 GB card. So the 7168 output rows are split into
PASSES (default 8 x 896); each pass is a full streamed backward over the layers with its rows' cotangent carried in fp32
on the GPU, the layer recomputed from its STORED batch-1 input state in chunks of CHUNK rows (batch dim), the MoE
routing PINNED to the batch-1 forward's choice (kimi_stream.gate_pinned; batched bf16 recompute flips routing), vjp in
the model dtype (bf16), the result accumulated back into the fp32 carry. The forward runs once: batch 1, every
layer's input state and routing kept on the GPU (~1.5 GB).

Prompt: --passages (a JSON list of {"text": ..., "category": ...}; default $KIMI_PASSAGES), entry --prompt, with GLM's
'[gMASK]<sop>' prefix removed if present, encoded with Kimi's tokenizer (its own special tokens), first 128 tokens.
The ids and their sha256 are recorded.
--layers N: SMOKE mode, the first N decoder layers only (output mix applied to layer N's state). For a quick check.
Writes <out>/l2_p<idx>.json (timings per layer kind, peak memory, finiteness, J norms) and <out>/l2_p<idx>_J.pt
(fp32 J_l for every recorded layer, CPU). One visible GPU:
  KIMI_K3_CKPT=/path/to/Kimi-K3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
    python -m kimi_k3.l2_one_prompt --passages passages.json --prompt 0 [--layers 4]
Optional: KIMI_GPU_LOCK=<file> makes the process hold an exclusive flock on that (existing) file for its whole life
and refuse to start if another job holds it.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # the repository root
from kimi_k3 import kimi_stream as K  # noqa: E402

GLM_PREFIX = "[gMASK]<sop>"
SKIP_FIRST = 16          # jlens.fitting.SKIP_FIRST_N_POSITIONS, as GLM-5.3's fit
S_MAX = 128


def prompt_ids(tok, idx, passages):
    p = json.load(open(passages))[idx]
    text = p["text"]
    if text.startswith(GLM_PREFIX):
        text = text[len(GLM_PREFIX):]
    ids = tok(text, add_special_tokens=True)["input_ids"][:S_MAX]
    return p, ids


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--passages", default=os.environ.get("KIMI_PASSAGES"),
                    help='JSON list of {"text": ..., "category": ...} (default: $KIMI_PASSAGES)')
    ap.add_argument("--prompt", type=int, default=0)
    ap.add_argument("--layers", type=int, default=None, help="smoke: first N decoder layers only")
    ap.add_argument("--passes", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=32, help="rows per recompute batch")
    ap.add_argument("--no-wcache", action="store_true", help="unpack experts per call (the slower, uncached path)")
    ap.add_argument("--wcache-headroom-gib", type=float, default=None,
                    help="also stop caching when less than this would stay free on the card (adaptive cap)")
    ap.add_argument("--wcache-gib", type=float, default=30.0, help="expert cache budget per layer (GiB); 24 gave peak 72.6 of 95.6, uncapped 90.1")
    ap.add_argument("--out", default=os.path.join(".", "out", "l2"))
    a = ap.parse_args()
    if not a.passages:
        raise SystemExit("no prompt file: pass --passages or set KIMI_PASSAGES")
    K.require_ckpt(K.CKPT)
    # Optional GPU lock (opt-in): if KIMI_GPU_LOCK names an existing lock file, this process holds an exclusive flock
    # on it for its whole life, non-blocking, so a busy card refuses the run instead of sharing it.
    lock_path = os.environ.get("KIMI_GPU_LOCK")
    if lock_path:
        import fcntl
        lock_fd = os.open(lock_path, os.O_RDONLY)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"GPU lock {lock_path} is held by another job; not starting")
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda:0")
    t_all = time.perf_counter()
    rec = {"prompt": a.prompt, "passes": a.passes, "chunk": a.chunk, "smoke_layers": a.layers, "wcache": not a.no_wcache,
           "wcache_gib": a.wcache_gib, "wcache_headroom_gib": a.wcache_headroom_gib}

    tc = K.load_text_config()
    model = K.build_skeleton(tc)
    ck = K.Checkpoint()
    from transformers import AutoTokenizer
    from transformers.masking_utils import create_causal_mask
    tok = AutoTokenizer.from_pretrained(K.CKPT, trust_remote_code=True)
    p, ids_list = prompt_ids(tok, a.prompt, a.passages)
    S, d = len(ids_list), tc.hidden_size
    nL = a.layers or tc.num_hidden_layers
    valid = torch.arange(SKIP_FIRST, S - 1, device=dev)
    rec.update(category=p.get("category"), n_tokens=S, n_valid=int(valid.numel()), layers=nL,
               ids_sha256=hashlib.sha256(json.dumps(ids_list).encode()).hexdigest())
    if S <= SKIP_FIRST + 1:
        raise SystemExit(f"prompt too short: {S} tokens")
    P, mm = K.PREFIX, model.model

    def load_named(module, names_to_rel):
        sd = {rel: ck.get(n).to(dev) for n, rel in names_to_rel.items()}
        missing, unexpected = module.load_state_dict(sd, strict=False, assign=True)
        if unexpected or any(m in sd for m in missing):
            raise RuntimeError(f"{missing} {unexpected}")

    load_named(mm.embed_tokens, {f"{P}model.embed_tokens.weight": "weight"})
    load_named(mm, {f"{P}model.output_attn_res_proj.weight": "output_attn_res_proj.weight",
                    f"{P}model.output_attn_res_norm.weight": "output_attn_res_norm.weight"})
    pos = torch.arange(S, device=dev)
    masks = {}

    def mask_for(B):
        if B not in masks:
            masks[B] = create_causal_mask(config=model.config, input_embeds=torch.zeros(B, S, d, device=dev, dtype=torch.bfloat16),
                                          attention_mask=None, cache_position=pos, past_key_values=None,
                                          position_ids=pos.unsqueeze(0).expand(B, -1))
        return masks[B]

    def run_layer(layer, h, br):
        B = h.shape[0]
        return layer(h, attention_mask=None if layer.is_linear_attn else mask_for(B),
                     position_ids=pos.unsqueeze(0).expand(B, -1), past_key_values=None, cache_position=pos,
                     block_residual=br)

    # ---- forward, batch 1, storing every layer's input state and routing ----
    t0 = time.perf_counter()
    with torch.no_grad():
        h = mm.embed_tokens(torch.tensor([ids_list], device=dev))
    mm.embed_tokens.to_empty(device="meta")
    br = h.new_zeros(S, 0, d)
    stored, choice, fwd = [], [None] * nL, []
    st = K.fast_streamer(tc, dev, layers=list(range(nL)))[0]
    try:
        for L in range(nL):
            piece = st.next()
            assert piece.key == L
            K.materialise_from_piece(model, piece, tc)
            layer = mm.layers[L]
            moe = getattr(layer, "block_sparse_moe", None)
            stored.append((h, br))
            t1 = time.perf_counter()
            with torch.no_grad():
                if moe is not None:
                    moe._record = []
                h, br = run_layer(layer, h, br)
                if moe is not None:
                    choice[L], moe._record = moe._record[0], None
            torch.cuda.synchronize(dev)
            fwd.append({"L": L, "kind": "KDA" if layer.is_linear_attn else "MLA", "run_s": round(time.perf_counter() - t1, 3),
                        "finite": bool(torch.isfinite(h).all())})
            ev = torch.cuda.Event(); ev.record()
            K.free_layer(model, L)
            st.release(piece, ev)
    finally:
        st.close()
    top = (h, br)
    rec["forward_s"] = round(time.perf_counter() - t0, 1)
    rec["forward_finite"] = all(x["finite"] for x in fwd)
    rec["blocks_at_top"] = int(br.shape[1])

    def expand(h1, br1, c):
        nb = br1.shape[1]
        return (h1.expand(c, S, d).contiguous().requires_grad_(True),
                br1.unsqueeze(0).expand(c, S, nb, d).reshape(c * S, nb, d).contiguous().requires_grad_(True))

    # J for the state entering each layer 0..nL-1, and the top state (index nL)
    Jsum = torch.zeros(nL + 1, d, d)                          # CPU fp32
    blk_fro = {}                                               # (l, m) -> squared Frobenius accumulated over rows
    pre_fro = torch.zeros(nL + 1)
    torch.cuda.reset_peak_memory_stats(dev)
    rows_per = math.ceil(d / a.passes)
    per_layer = []
    t_b = time.perf_counter()
    for pz in range(a.passes):
        r0, r1 = pz * rows_per, min(d, (pz + 1) * rows_per)
        R = r1 - r0
        if R <= 0:
            break
        nb_top = top[1].shape[1]
        g_h = torch.zeros(R, S, d, device=dev)                                   # fp32 carry, prefix
        g_b = torch.zeros(R, S, max(nb_top, 1), d, device=dev)                  # fp32 carry, blocks (max width)
        # output mix: cotangent e_i at valid targets, chunked
        for c0 in range(0, R, a.chunk):
            c = min(a.chunk, R - c0)
            hi, bi = expand(*top, c)
            y = mm._apply_output_attn_res(hi, bi)
            v = torch.zeros_like(y)
            rr = torch.arange(c, device=dev)
            v[rr[:, None], valid[None, :], (r0 + c0 + rr)[:, None]] = 1.0
            gh, gb = torch.autograd.grad(y, [hi, bi], grad_outputs=v, allow_unused=True)
            g_h[c0:c0 + c] = gh.float() if gh is not None else 0
            if nb_top:
                g_b[c0:c0 + c, :, :nb_top] = gb.float().reshape(c, S, nb_top, d) if gb is not None else 0
        nb = nb_top

        def record(l, nb_here):
            rows_p = g_h[:, valid].mean(1)                                        # [R, d]
            lens = rows_p.clone()
            pre_fro[l] += float(rows_p.pow(2).sum())
            for m in range(nb_here):
                rb = g_b[:, valid, m].mean(1)
                lens += rb
                blk_fro[(l, m)] = blk_fro.get((l, m), 0.0) + float(rb.pow(2).sum())
            Jsum[l, r0:r1] = lens.cpu()
            return bool(torch.isfinite(lens).all())

        fin_top = record(nL, nb)
        st = K.fast_streamer(tc, dev, layers=list(range(nL - 1, -1, -1)))[0]
        try:
            for L in range(nL - 1, -1, -1):
                tl = time.perf_counter()
                piece = st.next()
                assert piece.key == L
                K.materialise_from_piece(model, piece, tc)
                t_load = time.perf_counter() - tl
                layer = mm.layers[L]
                moe = getattr(layer, "block_sparse_moe", None)
                if moe is not None and not a.no_wcache:
                    moe._wcache = K.WeightCache(int(a.wcache_gib * 2**30), None if a.wcache_headroom_gib is None
                                                else int(a.wcache_headroom_gib * 2**30), dev)   # unpack once per layer per pass
                torch.cuda.reset_peak_memory_stats(dev)
                h1, b1 = stored[L]
                nb_in, nb_out = b1.shape[1], nb
                t1 = time.perf_counter()
                for c0 in range(0, R, a.chunk):
                    c = min(a.chunk, R - c0)
                    hi, bi = expand(h1, b1, c)
                    if moe is not None:
                        moe._pin = choice[L].repeat(c, 1)
                    ho, bo = run_layer(layer, hi, bi)
                    outs, cots = [ho], [g_h[c0:c0 + c].to(ho.dtype)]
                    if nb_out:
                        outs.append(bo)
                        cots.append(g_b[c0:c0 + c, :, :nb_out].reshape(c * S, nb_out, d).to(bo.dtype))
                    gi = torch.autograd.grad(outs, [hi, bi], grad_outputs=cots, allow_unused=True)
                    g_h[c0:c0 + c] = gi[0].float() if gi[0] is not None else 0
                    if nb_in:
                        g_b[c0:c0 + c, :, :nb_in] = gi[1].float().reshape(c, S, nb_in, d) if gi[1] is not None else 0
                    if moe is not None:
                        moe._pin = None
                    del hi, bi, ho, bo, outs, cots, gi
                torch.cuda.synchronize(dev)
                nb = nb_in
                fin = record(L, nb)
                per_layer.append({"pass": pz, "L": L, "kind": "KDA" if layer.is_linear_attn else "MLA",
                                  "load_s": round(t_load, 2), "vjp_s": round(time.perf_counter() - t1, 2),
                                  "blocks_in": nb_in, "finite": fin,
                                  "peak_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
                                  "wcache_gib": round(getattr(moe, "_wcache", None).nbytes / 2**30, 2)
                                  if getattr(moe, "_wcache", None) is not None else None,
                                  "wcache_over_budget": getattr(getattr(moe, "_wcache", None), "misses_over_budget", None)})
                ev = torch.cuda.Event(); ev.record()
                K.free_layer(model, L)
                st.release(piece, ev)
                if not fin:
                    raise FloatingPointError(f"non-finite J at layer {L}, pass {pz}")
        finally:
            st.close()
        del g_h, g_b
        torch.cuda.empty_cache()
        rec.setdefault("pass_s", []).append(round(time.perf_counter() - t_b, 1))
    rec["backward_s"] = round(time.perf_counter() - t_b, 1)
    rec["peak_gib"] = max([round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)]   # per-layer resets: take the max
                          + [x["peak_gib"] for x in per_layer])
    rec["all_finite"] = all(x["finite"] for x in per_layer) and rec["forward_finite"]
    rec["J_fro_over_sqrt_d"] = {l: round(float(Jsum[l].norm() / math.sqrt(d)), 5) for l in range(nL + 1)}
    rec["prefix_fro"] = {l: round(math.sqrt(float(pre_fro[l])), 4) for l in range(nL + 1)}
    rec["block_fro"] = {f"{l}:{m}": round(math.sqrt(v), 4) for (l, m), v in sorted(blk_fro.items())}
    import statistics as stt
    for kind in ("KDA", "MLA"):
        v = [x["vjp_s"] for x in per_layer if x["kind"] == kind]
        rec[f"vjp_s_median_{kind}"] = round(stt.median(v), 2) if v else None
    rec["load_s_median"] = round(stt.median([x["load_s"] for x in per_layer]), 2) if per_layer else None
    rec["forward"] = fwd
    rec["per_layer"] = per_layer
    rec["total_s"] = round(time.perf_counter() - t_all, 1)
    tag = f"l2_p{a.prompt}" + (f"_smoke{a.layers}" if a.layers else "")
    torch.save(Jsum, os.path.join(a.out, tag + "_J.pt"))
    with open(os.path.join(a.out, tag + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("prompt", "n_tokens", "layers", "forward_s", "backward_s", "peak_gib",
                                          "all_finite", "vjp_s_median_KDA", "vjp_s_median_MLA", "load_s_median",
                                          "total_s")}, indent=1))


if __name__ == "__main__":
    main()
