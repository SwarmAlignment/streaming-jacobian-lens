#!/usr/bin/env python3
"""fit_selftest.py -- checks for fit_glm53.py / merge_lens.py before the real fit (truncated GLM-5.3, one GPU).

1. make_manifest: a test manifest for half 0 from one or more text files (each text's first 128 GLM-5.3 token ids,
   no special tokens added: start each text with "[gMASK]<sop>", GLM's document start), in the format fit_glm53.py
   reads.
2. compare: two jlens fit checkpoints must be equal bit for bit, e.g. a fit_glm53.py run stopped after 1 prompt and
   resumed against a straight 2-prompt run (both truncated with --n-layers), or two runs of the same prompt on
   different GPUs.
Usage: python -m glm53.fit_selftest make_manifest OUT.json TEXT_FILE [TEXT_FILE ...]
       python -m glm53.fit_selftest compare A.pt B.pt
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root


def ids_sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def make_manifest(out, text_files):
    from transformers import AutoTokenizer

    from glm53 import glm53_stream as gs

    tok = AutoTokenizer.from_pretrained(gs.require_ckpt(gs.CKPT))
    texts = [open(p, encoding="utf-8").read() for p in text_files]
    P = []
    for i, t in enumerate(texts):
        ids = tok(t, add_special_tokens=False).input_ids[:128]
        if len(ids) < 128:
            raise SystemExit(f"{text_files[i]}: {len(ids)} tokens, need at least 128")
        P.append({"idx": i, "gpu": 0, "local_idx": i, "category": "test", "n_tok": 128, "ids": ids,
                  "ids_sha256": ids_sha(ids)})
    json.dump({"n_tok": 128, "prompts": P}, open(out, "w"))
    print(out, [p["ids_sha256"][:12] for p in P])


def compare(a, b):
    A = torch.load(a, map_location="cpu", weights_only=True)
    B = torch.load(b, map_location="cpu", weights_only=True)
    ka = A["jacobian_sum"]
    kb = B["jacobian_sum"]
    assert sorted(ka) == sorted(kb), (sorted(ka), sorted(kb))
    out = {"a": a, "b": b, "n_done": [A["n_done"], B["n_done"]], "layers": sorted(ka)}
    out["bit_equal"] = all(torch.equal(ka[l], kb[l]) for l in ka)
    out["max_abs_diff"] = max(float((ka[l] - kb[l]).abs().max()) for l in ka)
    out["max_rel_fro"] = max(float((ka[l] - kb[l]).norm() / ka[l].norm()) for l in ka)
    print(json.dumps(out))
    return out["bit_equal"]


if __name__ == "__main__":
    if sys.argv[1] == "make_manifest":
        make_manifest(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
