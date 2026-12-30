#!/usr/bin/env python3
"""step2_compare.py -- compare a streamed forward (step2_forward) with the reference (step2_reference).

Both files hold input_ids [S], resid [L+1, S, H], final_norm [S, H], logits [S, V].
Reports, per position: top-1 agreement, top-10 set overlap, the reference's top-1/top-2 margin,
KL(ref || ours) of the next-token distributions, and |logit difference|; per layer: relative L2
difference of the residual (all tokens, and without token 0, whose residual norm is much larger)
and cosine similarity.

Pass criteria (fixed 2026-10-09 before the full-model comparison was run):
  ids_equal          the two runs saw the same token ids
  top1_where_clear   top-1 agrees at every position where the reference's top-1 leads its top-2 by
                     >= 0.5 logits (closer calls may flip on bf16 noise and are listed, not failed)
  top10_overlap      mean top-10 set overlap >= 0.9
  finite             no NaN/Inf in either file
The max |logit difference| is reported, not gated: bf16 rounding differs between the two paths
(SDPA vs eager attention, grouped_mm vs per-expert loop) and compounds over 78 layers; above ~2
logits it should be explained before the lens fit relies on the streamed path.

Usage: python -m glm53.step2_compare out/fwd/fwd_main.safetensors out/fwd/fwd_ref_main.safetensors \
           --out compare_main.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from safetensors.torch import load_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ours")
    ap.add_argument("ref")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=os.environ.get("GLM53_CKPT"),
                    help="tokenizer directory, for decoding tokens in the report only (default: $GLM53_CKPT)")
    ap.add_argument("--margin", type=float, default=0.5)
    a = ap.parse_args()
    A, B = load_file(a.ours), load_file(a.ref)
    R: dict = {"ours": a.ours, "ref": a.ref, "checks": {}}
    R["checks"]["ids_equal"] = torch.equal(A["input_ids"], B["input_ids"])
    la, lb = A["logits"].float(), B["logits"].float()
    S, V = lb.shape
    R["checks"]["finite"] = all(bool(torch.isfinite(t.float()).all()) for t in (*A.values(), *B.values())
                                if t.is_floating_point())
    d = (la - lb).abs()
    R["logits"] = {"shape": [S, V], "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                   "ref_absmax": float(lb.abs().max()), "ref_std": float(lb.std()),
                   "max_abs_diff_per_pos": [round(float(x), 4) for x in d.max(-1).values]}
    ta, tb = la.topk(10, -1).indices, lb.topk(10, -1).indices
    vb = lb.topk(2, -1).values
    margin = (vb[:, 0] - vb[:, 1])
    pa, pb = la.log_softmax(-1), lb.log_softmax(-1)
    kl = (pb.exp() * (pb - pa)).sum(-1)
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        dec = lambda i: tok.decode([int(i)])  # noqa: E731
    except Exception as e:  # tokens are cosmetic here
        R["tokenizer_error"] = repr(e)
        dec = str
    pos = []
    for p in range(S):
        sa, sb = set(ta[p].tolist()), set(tb[p].tolist())
        pos.append({"pos": p, "top1_ours": dec(ta[p, 0]), "top1_ref": dec(tb[p, 0]),
                    "top1_agree": bool(ta[p, 0] == tb[p, 0]), "top10_overlap": len(sa & sb) / 10,
                    "top10_same_order": bool(torch.equal(ta[p], tb[p])),
                    "ref_margin": round(float(margin[p]), 4), "kl_ref_ours": float(kl[p]),
                    "max_abs_logit_diff": round(float(d[p].max()), 4)})
    R["positions"] = pos
    R["top1_agree_count"] = sum(x["top1_agree"] for x in pos)
    R["top1_flips"] = [x for x in pos if not x["top1_agree"]]
    R["top10_overlap_mean"] = sum(x["top10_overlap"] for x in pos) / S
    R["top10_overlap_min"] = min(x["top10_overlap"] for x in pos)
    R["top10_same_order_count"] = sum(x["top10_same_order"] for x in pos)
    R["kl_mean"] = float(kl.mean())
    R["kl_max"] = float(kl.max())
    R["checks"]["top1_where_clear"] = all(x["top1_agree"] for x in pos if x["ref_margin"] >= a.margin)
    R["checks"]["top10_overlap"] = R["top10_overlap_mean"] >= 0.9

    ra, rb = A["resid"].float(), B["resid"].float()
    if ra.shape != rb.shape:
        R["resid_shape_mismatch"] = [list(ra.shape), list(rb.shape)]
    else:
        layers = []
        for l in range(ra.shape[0]):
            x, y = ra[l], rb[l]
            dd = x - y
            layers.append({
                "index": l, "after_layer": l - 1,
                "rel_l2": float(dd.norm() / y.norm().clamp_min(1e-30)),
                "rel_l2_no_tok0": float(dd[1:].norm() / y[1:].norm().clamp_min(1e-30)),
                "cos_min_over_tokens": float(torch.nn.functional.cosine_similarity(x, y, dim=-1).min()),
                "max_abs": float(dd.abs().max()), "ref_rms": float(y.pow(2).mean().sqrt())})
        R["resid"] = layers
        R["resid_rel_l2_max"] = max(x["rel_l2"] for x in layers)
        R["resid_rel_l2_last"] = layers[-1]["rel_l2"]
    fa, fb = A["final_norm"].float(), B["final_norm"].float()
    R["final_norm_rel_l2"] = float((fa - fb).norm() / fb.norm())
    R["pass"] = all(R["checks"].values())
    json.dump(R, open(a.out, "w"), indent=1)
    summary = {k: R[k] for k in ("checks", "pass", "top1_agree_count", "top10_overlap_mean", "top10_overlap_min",
                                 "top10_same_order_count", "kl_mean", "kl_max", "final_norm_rel_l2")}
    summary["logits"] = {k: v for k, v in R["logits"].items() if k != "max_abs_diff_per_pos"}
    if "resid" in R:
        summary["resid_rel_l2_max"] = R["resid_rel_l2_max"]
        summary["resid_rel_l2_last"] = R["resid_rel_l2_last"]
        summary["resid_rel_l2_every_10"] = {x["after_layer"]: round(x["rel_l2"], 5) for x in R["resid"]
                                            if x["index"] % 10 == 0 or x["index"] == len(R["resid"]) - 1}
    summary["top1_flips"] = [(x["pos"], x["top1_ours"], x["top1_ref"], x["ref_margin"]) for x in R["top1_flips"]]
    print(json.dumps(summary, indent=1))
    sys.exit(0 if R["pass"] else 1)


if __name__ == "__main__":
    main()
