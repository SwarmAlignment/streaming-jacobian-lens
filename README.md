# streaming-jacobian-lens

This code fits Anthropic's Jacobian lens ([anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens),
Apache-2.0) on models much larger than GPU memory. It streams one decoder layer at a time from NVMe to one GPU.
There are two model ports: GLM-5.3 (FP8 block-scaled weights) and Kimi-K3 (MXFP4 routed experts, with an
attention-residual state in place of a single residual stream).

**In one line:** a full forward pass of GLM-5.3 (755 GB) takes **44 s on one GPU, 24 times faster** than the same pass
through transformers' own offloading (18 min, most of it loading), using 37 GiB of GPU memory and 20 GiB of RAM instead
of 79 GiB and 235 GiB, with the same top answer at all 32 positions. Fitting the lens, which stock jlens cannot do at
this size at all, takes about 10 minutes per prompt for GLM-5.3 and about 4 hours per prompt for Kimi-K3 (1.45 TB) on
one 96 GB card. Every number below comes from the build logs.

## Why

jlens' `fit` keeps one autograd graph over every layer, so the whole model has to be resident. Neither model fits:

- the GLM-5.3 checkpoint is 755,617,140,416 bytes (78 decoder layers plus one MTP layer, FP8 e4m3 with 128x128 block
  scales); one bf16-dequantised MoE layer alone is 18.398 GiB on the GPU;
- the Kimi-K3 snapshot is 1,454 GB (93 decoder layers, 896 routed experts per MoE layer).

Everything here was built and measured on one workstation GPU, an RTX PRO 6000 Blackwell (96 GB), with 256 GB of
RAM and two NVMe drives.

## How it works

- **Streamed reader** (`glm53/glm53_reader.py`). The reader plans each piece (the embedding, one decoder layer, or
  the head) as 4096-aligned spans of the safetensors shards. A reader thread runs parallel `preadv` calls
  (O_DIRECT, 16 threads, 32 MiB chunks) into two page-locked host buffers. An uploader thread copies each buffer to
  one of two raw GPU buffers on its own CUDA stream. The caller makes typed views, dequantises, runs the layer and
  hands the buffer back with a CUDA event. While layer i runs, layer i+1 is uploading and layer i+2 is being read.
  The same reader serves Kimi-K3.
- **Model pieces** (`glm53/glm53_stream.py`, `kimi_k3/kimi_stream.py`). The transformers model is built on the meta
  device, and one layer at a time is materialised and then freed back to meta.
  - GLM-5.3: FP8 is dequantised to bf16 with the configured 128x128 blocks, including ragged edge blocks.
  - Kimi-K3: routed experts stay packed (MXFP4) on the GPU and are unpacked inside the MoE forward. A custom
    autograd function re-unpacks them in backward. An optional byte-capped cache (`WeightCache`) holds each used
    expert unpacked once per layer per pass.
- **Streamed backward** (`glm53/glm53_backward.py`, `kimi_k3/l2_one_prompt.py`). This is jlens' per-prompt estimator,
  reorganised by layer:
  1. A batch-1 forward stores each layer's input and its discrete choices: the DSA key selection and the MoE
     top-k.
  2. The backward walks the layers in reverse, carrying the cotangent for all output rows in fp32. For each layer it
     recomputes the forward from the stored input on a batch of replicas, with routing pinned to the forward's
     choice, and pushes the cotangent through the layer's VJP in chunks.
  3. J_l is the mean over valid source positions of the cotangent at layer l's input. As in jlens, the cotangent is
     one-hot at every valid target position (positions 16..S-2).
  - GLM-5.3 carries all 6144 rows at once.
  - Kimi-K3 splits its 7168 rows into passes (default 8), because its state is up to 9 vectors per position.
- **Fit and merge** (`glm53/fit_glm53.py`, `glm53/merge_lens.py`). The fit runs one prompt at a time over a fixed
  prompt manifest, split into two halves. After every prompt it writes a resumable checkpoint in jlens' `fit` format.
  On one card the halves run one after the other. A second card, if you have one, can take the other half at the
  same time. The halves are combined on the CPU with `jlens.JacobianLens.merge`.

## Measured results

These figures come from the build logs. Except where noted, the GLM-5.3 runs used a 32-token prompt for the forward
and 128-token prompts for the lens.

**GLM-5.3**
- Reader self-test: a layer assembled from the streamed raw bytes is **bit-identical** to one assembled with
  safetensors `get_tensor` (layer 3: 16 tensors, 9,868,032,768 elements; layer 10: 21 tensors, 9,877,404,672
  elements). The block dequantiser matches an independent dequantiser bit for bit. It also matches transformers'
  `Fp8Dequantize` on every shape that function accepts; that function refuses `kv_a_proj_with_mqa` [576, 6144].
- Streamed forward, all 78 layers, 32 tokens, one GPU: **43.8 s** from first read to logits (47.9 s for the whole
  process). It read 745,586,475,008 bytes. The median MoE layer took 0.582 s to read (17.0 GB/s), and compute took
  0.007 s per layer. The forward is read-bound: compute waited 36.1 s of the 43.8 s.
  Peak VRAM was 36.93 GiB allocated (38.19 GiB reserved; nvidia-smi max 39,882 MiB). Peak process RAM (VmHWM) was
  20.5 GiB, of which 18.4 GiB is the two pinned buffers.
- Reference: the same ids through transformers' own loader (`FineGrainedFP8Config(dequantize=True)`) with
  accelerate offload to GPU, CPU RAM and disk.
  - Times: 868.3 s load, 194.4 s forward, 1064.6 s total.
  - Memory: 78.97 GiB GPU allocated; VmHWM 234.8 GiB; a 1,302,880,316,736-byte offload folder.
  - The log puts it as: the streamed forward is **24x faster** than transformers' offload path, and uses 37 GiB
    VRAM / 20.5 GiB RAM against its 79 GiB / 235 GiB.
  - Agreement (`step2_compare.py`, with criteria fixed before the run): top-1 agrees at 32/32 positions, mean top-10
    overlap is 0.934 and max |delta logit| is 1.758. The remaining per-token differences trace to MoE routing
    near-ties (8th/9th expert margins of about 1e-5) flipped by bf16 rounding.
- Lens backward, one 128-token prompt on one GPU: forward 47.8 s, backward 524.8 s, total process **586.9 s (9.78
  min)**. The backward is compute-bound: the median MoE layer VJP is 6.42 s = 48 chunks x 0.134 s, and reading is
  hidden. Peak VRAM was 73.26 GiB allocated (75.35 GiB reserved; nvidia-smi 77,944 MiB). VmHWM was 31.5 GiB.
- The layer-by-layer estimator matched stock `jacobian_for_prompt` on a tiny random GlmMoeDsa model to 2.1e-7
  (fp32, worst per-layer relative Frobenius error). That check script is not in this release.
- Fit driver: the fit's J is bit-identical to the validated per-prompt code; a stopped-and-resumed run is
  bit-identical to a straight one; and `merge_lens.py --selftest` matches a joint fit to 1.2e-7.
- 100-prompt fit: two halves of 45 prompts, median 605.2 s and 593.0 s per prompt, 7 h 37 min per half. The two
  halves of this run went to two cards at once. On one card they run back to back, so the fit takes about 15 hours
  (computed from those medians, not timed as one run). Merging the halves on the CPU took 28 s with a 33.3 GB peak.
- On jlens' lens-eval sets (549 items, scored with this project's implementation of the jlens README protocol, not
  the paper's numbers), pass@1 / pass@10 / pass@100:

  | lens | pass@1 | pass@10 | pass@100 |
  |---|---|---|---|
  | logit lens | 0.216 | 0.470 | 0.736 |
  | J-lens, 10 prompts | 0.300 | 0.586 | 0.851 |
  | J-lens, 100 prompts | 0.276 | 0.564 | 0.826 |

**Kimi-K3**
- The MXFP4 decoder (lookup table) equals an independent bit-arithmetic decoder and compressed-tensors 0.19's own
  unpacker, **bit for bit on 9 of 9** expert matrices.
- The differentiable MoE path is **bit-equal** to the snapshot's own `moe_infer` in forward. Its custom backward is
  bit-equal to plain `F.linear` on dequantised weights.
- Whole model streamed over three prompts: teacher-forced top-1 0.908 / 0.896 / 0.906. With the streamed reader the
  3-prompt pass takes **119.8 s** against 667.1 s with safetensors `get_tensor` (5.6x faster, identical outputs).
- **L1 gate** (`tests/l1_gate.py`, a tiny random Kimi in fp32): at R=1 the streamed estimator is **bit-identical** to
  full autograd. The relative error is exactly 0.0 for every layer, the prefix, each block and the summed lens.
  Batched rows stay within 3.3e-4 across runs; this residue is the KDA kernels' batch-shape numerics. With every
  layer eager MLA, every error is <= 8.5e-7.
- Unpack-once expert cache plus `torch.split`: about 7x faster, with J bit-identical (relative difference exactly 0.0)
  on a 4-layer smoke run.
- Full depth (93 layers, 8 passes, chunk 32), one prompt at a time on one 96 GB GPU:

  | prompt | forward | backward | peak GPU |
  |---|---|---|---|
  | 0 (cache cap 12 GiB) | 107 s | 13,552 s (3.8 h) | 83.6 GiB |
  | 1 (`--wcache-gib 80 --wcache-headroom-gib 16`) | 105 s | 14,313 s (4.0 h) | 84.4 GiB |
  | 2 (same) | 120 s | 14,047 s (3.9 h) | 84.5 GiB |
  | 3 (same) | not recorded | 14,115 s (3.9 h) | 84.5 GiB |

  All were finite. Each prompt's J (94 x 7168^2 fp32) is 19.3 GB on disk.

## Hardware it was measured on

The workstation had:
- one NVIDIA RTX PRO 6000 Blackwell Workstation Edition (97,887 MiB) per job, power-capped at 450 W;
- 256 GB RAM;
- two PCIe 5 NVMe SSDs in RAID0 (28.9 GB/s measured O_DIRECT read).

Software: NVIDIA driver 580.178.04 (CUDA 13.0) and torch 2.14.1+cu130. GLM-5.3 ran with transformers 5.19.0,
safetensors 0.8.0 and accelerate 1.15.0, plus jlens at commit 581d398613e5602a5af361e1c34d3a92ea82ba8e. Kimi-K3 ran
with transformers 4.56.2, the version its snapshot's modelling code needs, and flash-linear-attention 0.5.2.

All code here uses one GPU per process and never moves tensors between GPUs, so it needs no NVLink or peer copies.

## What you need

- **GLM-5.3 forward:** one GPU with about 40 GB. The measured peak was 36.93 GiB allocated (38.19 GiB reserved,
  nvidia-smi 39,882 MiB). You also need about 20.5 GiB of host RAM.
- **GLM-5.3 lens fit** (forward + backward at `--dim-batch 128`): the measured peak was 73.26 GiB allocated (nvidia-smi
  77,944 MiB), on a 96 GB card, with 31.5 GiB of host RAM per process. In a per-layer check, `--dim-batch 64` peaked at
  63.9 GiB.
- **Kimi-K3 full-depth backward:** the peak was 83.6-84.5 GiB on a 96 GB card.
- **Disk:** a local copy of the checkpoint on fast NVMe. Each forward reads the whole model once. The GLM-5.3 forward is
  read-bound at about 17 GB/s.
- **Packages:**
  - GLM-5.3: torch, transformers with `glm_moe_dsa`, safetensors, numpy and accelerate (accelerate only for the
    reference), plus the jacobian-lens package: `pip install -e /path/to/jacobian-lens`, a checkout of
    github.com/anthropics/jacobian-lens.
  - Kimi-K3: the transformers version its snapshot's code requires (4.56.2), which jlens does not support, so use a
    separate environment. You also need flash-linear-attention for the KDA layers.

## On a smaller machine

Measured on our hardware, the limits for a cheaper box (for example 64 GB of RAM, one 48 GB card, two NVMe drives):
- **Reading a model through an already-fitted lens: fits.** The GLM-5.3 forward pass peaked at 36.93 GiB on the GPU
  and 20.5 GiB of host RAM.
- **Fitting a new lens: not measured below 64 GB of GPU memory.** The smallest setting tried (`--dim-batch 64`) peaked
  at 63.9 GiB for GLM-5.3; Kimi-K3's backward peaked at 83.6-84.5 GiB. Smaller settings may fit a 48 GB card at lower
  speed; we have not measured that.
- **Drives set the speed**, because every pass reads the whole checkpoint. Ours were two PCIe 5 NVMe in RAID0 (28.9 GB/s
  measured); the forward was read-bound at about 17 GB/s per layer. Slower drives slow it in proportion. The checkpoints
  need 755 GB (GLM-5.3) and 1.45 TB (Kimi-K3) of local NVMe.

## How to run

Run everything from the repository root. Keep one GPU visible per process.

```bash
export GLM53_CKPT=/path/to/GLM-5.3          # local copy of zai-org/GLM-5.3
export KIMI_K3_CKPT=/path/to/Kimi-K3        # local copy of moonshotai/Kimi-K3 (also supplies its modelling code)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
```

GLM-5.3 (outputs go under `./out/` by default):

```bash
python glm53/layer_bytes.py "$GLM53_CKPT"                       # bytes per layer, from shard headers only
python -m glm53.step2_forward --check-layer 3                   # streamed assembly == safetensors path, bit for bit
python -m glm53.step2_forward --tag main                        # streamed forward, 32-token prompt
python -m glm53.step2_reference --map full --tag ref_main       # transformers + accelerate reference (about 1.3 TB of
                                                                #   offload disk, deleted afterwards; ~235 GiB RAM)
python -m glm53.step2_compare out/fwd/fwd_main.safetensors out/fwd/fwd_ref_main.safetensors --out out/fwd/compare.json

# driver checks on a 4-layer truncation (texts: plain files starting with "[gMASK]<sop>", >= 128 tokens each)
python -m glm53.fit_selftest make_manifest out/test_manifest.json a.txt b.txt
M="--manifest out/test_manifest.json --half 0 --n-layers 4 --out-dir out/fit_test"
python -m glm53.fit_glm53 $M --tag _a --stop-after 1 && python -m glm53.fit_glm53 $M --tag _a   # stop, resume
python -m glm53.fit_glm53 $M --tag _b                                                            # straight run
python -m glm53.fit_selftest compare out/fit_test/ckpt_half0_a.pt out/fit_test/ckpt_half0_b.pt
JLENS_REPO=/path/to/jacobian-lens python -m glm53.merge_lens --selftest

# the fit on one card: the manifest's prompts carry "gpu": 0 or 1 (format in fit_glm53.py); run the halves in turn
python -m glm53.fit_glm53 --manifest manifest.json --half 0
python -m glm53.fit_glm53 --manifest manifest.json --half 1
python -m glm53.merge_lens --ckpts out/fit/ckpt_half0.pt out/fit/ckpt_half1.pt --out out/fit/lens.pt
```

Rerunning `fit_glm53` resumes from its checkpoint. It refuses a checkpoint whose manifest, half or prompt order does
not match. With a second card you can run `--half 1` on it at the same time; start it about 300 s after the first,
so that the two forwards do not compete for the disk (the log measured each doubled forward at 99 s instead of 48).

Kimi-K3:

```bash
python tests/l1_tiny_probe.py                                   # tiny random Kimi: forward + backward in fp32
KIMI_L1_RS=1,16,64 KIMI_L1_PIN=1 python tests/l1_gate.py        # gate: R=1 exact, batched <= 1e-3
python -m kimi_k3.l2_one_prompt --passages passages.json --prompt 0 --layers 4          # 4-layer smoke
python -m kimi_k3.l2_one_prompt --passages passages.json --prompt 0 --passes 8 --chunk 32 \
    --wcache-gib 80 --wcache-headroom-gib 16                    # full depth, the settings of prompts 1-3
```

- The tiny-model gates need a CUDA GPU. They read only the snapshot's config and modelling code, no weights.
- `passages.json` is a JSON list of `{"text": ..., "category": ...}`; the first 128 Kimi tokens of each text are used.
- Setting `KIMI_GPU_LOCK=<existing file>` makes `l2_one_prompt` hold an exclusive flock on that file and refuse to
  start if another job holds it.
- `l2_one_prompt` writes `out/l2/l2_p<N>.json` (timings, memory, norms) and `l2_p<N>_J.pt`.

## Limitations

- **FP8 and MXFP4.** The lens is the Jacobian of the **bf16-dequantised** model: weights are exactly
  `fp8 * scale` (or the decoded MXFP4), cast to bf16. The serving stack's dynamic activation quantisation is not
  simulated, so this is not the Jacobian of an FP8-activation serve.
- **Discrete choices are held fixed.** The MoE top-k and the GLM-5.3 DSA key selection are pinned to the batch-1
  forward's. Gradients flow through the chosen experts and their gate weights, not through the choice. At 128 tokens,
  DSA selects every key, so GLM-5.3 attention is exactly dense causal MLA. Tokens whose 8th and 9th experts are
  near-tied sit next to a discontinuity.
- **Kimi-K3's residual-state definition is a choice.** Kimi-K3 has no single residual stream: the state entering
  layer l is a prefix sum plus up to 8 stored block vectors, and later layers read earlier blocks directly.
  - The lens implemented here is the uniform-shift Jacobian J_l = sum over m of dy/dS_l[m]. Here S_l is the whole
    state (prefix and every block), and y is the output mix `_apply_output_attn_res` before the final norm.
  - It was chosen from three candidates: the mixed sublayer input, the prefix sum, and the whole state.
  - Only per-block Frobenius norms are kept, not the per-block matrices.
  - The uniform shift decays at later block boundaries, so it is comparable to GLM-5.3's lens only as the
    uniform-shift derivative.
- **Precision.** Layer branches are differentiated in bf16 like stock jlens; the carried cotangent is fp32. On
  GLM-5.3, a lens row of the bf16 path was within 0.06-0.075% of the exact fp64 VJP of the same weights.
- **Kimi-K3 is slow and storage-heavy.** One prompt is about 4 h on one card, and each prompt's J is 19.3 GB. The
  expert-cache default (`--wcache-gib 30`) ran out of memory at full depth, so use the settings above. The log records
  one prompt's per-layer J norms on a different scale from another's; check the normalisation before comparing
  prompts.
- **Not included:** the per-prompt GLM-5.3 driver and its tiny-model check against stock jlens; the prompt-set builder
  and evaluation scripts; and a Kimi-K3 multi-prompt merge. All figures come from one machine.

## A shortcut that did not work (December 2026)

Kimi-K3's 4 hours per prompt come from carrying all 7,168 output rows backward. We tested a random-sketch shortcut, a
backward pass with a few hundred random rows instead, on 9 prompts' exact Jacobians. It keeps 91-98% of the lens's
strength in the first half of the model, but toward the top, where the lens is close to full rank, it reads the right
top word only 3-57% of the time. Reading the sketch faithfully needs one extra forward pass per layer, which costs
about 2.7 times the exact engine. So the exact engine stays. The one cheap pass is still useful for a single thing:
it measures each layer's overall lens strength to within about 5%, which can pick out the prompts worth running
exactly.

## License

Apache-2.0 (see `LICENSE`). See `NOTICE` for the credit to anthropics/jacobian-lens. The model weights and the
Kimi-K3 snapshot's modelling code are not part of this repository and carry their own licenses.
