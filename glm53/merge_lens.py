#!/usr/bin/env python3
"""merge_lens.py -- combine the per-GPU fit checkpoints into one JacobianLens, on the CPU (jlens' own merge).

Each fit_glm53.py half writes a jlens fit checkpoint (jacobian_sum, n_done, ...). A checkpoint becomes a lens as
jlens.fitting.fit returns one: J_l = jacobian_sum[l] / n_done, n_prompts = n_done. The halves are then combined with
jlens.JacobianLens.merge (the n_prompts-weighted mean), which equals one fit over all their prompts.

  python -m glm53.merge_lens --ckpts out/fit/ckpt_half0.pt out/fit/ckpt_half1.pt --out out/fit/lens_n10.pt
  JLENS_REPO=/path/to/jacobian-lens python -m glm53.merge_lens --selftest
      # merge(fit(A), fit(B)) == fit(A + B) with stock jlens on its tiny model, through the checkpoint route this
      # driver uses too. The tiny model lives in the jacobian-lens source checkout's tests/, hence JLENS_REPO.
The merged lens is saved with JacobianLens.save in float32 (jlens' default is fp16; fp32 keeps the evaluation exact),
and a sidecar <out>.json records inputs, their sha256, n_prompts and the prompt ids merged.
Needs the jacobian-lens package (pip install it from github.com/anthropics/jacobian-lens).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile

import torch
from jlens import JacobianLens


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def ckpt_to_lens(path: str):
    st = torch.load(path, map_location="cpu", weights_only=True)
    n = st["n_done"]
    js = st.pop("jacobian_sum")
    J = {l: js[l].div_(n) for l in sorted(js)}  # in place: no second copy of 11.6 GB
    d = next(iter(J.values())).shape[0]
    meta = {k: v for k, v in st.items()}
    return JacobianLens(jacobians=J, n_prompts=n, d_model=d), meta


def selftest():
    repo = os.environ.get("JLENS_REPO")
    if not repo:
        raise SystemExit("--selftest needs jlens' tiny test model: set JLENS_REPO to a source checkout of "
                         "github.com/anthropics/jacobian-lens")
    sys.path.insert(0, repo)
    from jlens.fitting import fit
    from tests import tiny
    from tests.tiny import TinyDecoder

    # jlens' tiny blocks are linear (h + 0.1 W h), so every prompt has the SAME Jacobian and a merge test on them
    # cannot fail. Make the blocks nonlinear so per-prompt J differ (checked by the negative control below).
    tiny._ResidualBlock.forward = lambda self, h: h + torch.tanh(3.0 * self.linear(h))
    torch.manual_seed(0)
    model = TinyDecoder(n_layers=5, d_model=8)
    A = ["abcdefghij " * 5, "klmnopqrst " * 6]
    B = ["uvwxyzabcd " * 5, "the quick brown fox " * 4, "jumps over the lazy dog " * 3]
    kw = dict(source_layers=[0, 1, 2, 3], dim_batch=4, max_seq_len=64)
    with tempfile.TemporaryDirectory() as td:
        fa = fit(model, A, checkpoint_path=os.path.join(td, "a.pt"), **kw)
        fb = fit(model, B, checkpoint_path=os.path.join(td, "b.pt"), **kw)
        fab = fit(model, A + B, **kw)
        la, _ = ckpt_to_lens(os.path.join(td, "a.pt"))
        lb, _ = ckpt_to_lens(os.path.join(td, "b.pt"))
    m_obj = JacobianLens.merge([fa, fb])
    m_ckpt = JacobianLens.merge([la, lb])
    res = {"n_prompts": [m_obj.n_prompts, m_ckpt.n_prompts, fab.n_prompts]}
    res["max_abs_merge_vs_joint"] = max(float((m_obj.jacobians[l] - fab.jacobians[l]).abs().max())
                                        for l in fab.source_layers)
    res["max_abs_ckptmerge_vs_joint"] = max(float((m_ckpt.jacobians[l] - fab.jacobians[l]).abs().max())
                                            for l in fab.source_layers)
    res["max_abs_J"] = max(float(fab.jacobians[l].abs().max()) for l in fab.source_layers)
    # negative control: merge weighting matters (unweighted mean of A and B lenses differs from the joint fit)
    res["unweighted_mean_vs_joint"] = max(float(((fa.jacobians[l] + fb.jacobians[l]) / 2 - fab.jacobians[l]).abs().max())
                                          for l in fab.source_layers)
    ok = (res["n_prompts"] == [5, 5, 5] and res["max_abs_merge_vs_joint"] < 1e-6
          and res["max_abs_ckptmerge_vs_joint"] < 1e-6 and res["unweighted_mean_vs_joint"] > 1e-4)
    res["pass"] = ok
    print(json.dumps(res))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    lenses, metas, rec = [], [], {"inputs": []}
    for p in a.ckpts:
        rec["inputs"].append({"path": p, "sha256": sha256_file(p)})
        lens, meta = ckpt_to_lens(p)
        lenses.append(lens)
        metas.append(meta)
    for k in ("source_layers", "target_layer", "skip_first", "manifest_sha256"):
        vals = [m.get(k) for m in metas]
        if any(v != vals[0] for v in vals):
            raise SystemExit(f"checkpoints disagree on {k}: {vals}")
    done = [i for m in metas for i in m.get("done_global_idx", [])]
    if len(done) != len(set(done)):
        raise SystemExit(f"checkpoints overlap in prompts: {sorted(done)}")
    merged = JacobianLens.merge(lenses)
    del lenses
    merged.save(a.out, dtype=torch.float32)
    rec.update({"out": a.out, "out_sha256": sha256_file(a.out), "n_prompts": merged.n_prompts,
                "prompts_global_idx": sorted(done), "per_input_n": [m["n_done"] for m in metas],
                "manifest_sha256": metas[0].get("manifest_sha256"), "source_layers": [merged.source_layers[0],
                                                                                    merged.source_layers[-1]],
                "saved_dtype": "float32"})
    json.dump(rec, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
