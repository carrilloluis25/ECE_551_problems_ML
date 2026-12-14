# Project Roadmap: Fast Diffusion Models for Medical Image Translation on HPC

**Repo:** ECE_551_problems_ML
**Source models surveyed:** [pattichis/AIM](https://github.com/pattichis/AIM)
**Primary target model:** [Fast-DDPM](https://github.com/mirthAI/Fast-DDPM) (Jiang et al., JBHI 2025)
**Cluster:** UNM Alliance HPC — Easley (36× L40S + 8× H100). Everything in this project runs on Easley.
**Duration:** 2 semesters

## Goal

Reproduce Fast-DDPM's published results for medical image-to-image diffusion on
the lab's HPC cluster, establish a reusable HPC workflow (environment, job
scripts, checkpointing), then extend the work along two axes: new
datasets/configurations, and a hardware comparison (L40S vs. H100).
Document the process as a tutorial so the workflow is reproducible by others
in the lab.

**Chosen direction (added Nov 2, 2026):** make Fast-DDPM training and inference
as fast as possible on Easley, while holding quality at the reproduced
**37.46 dB PSNR / 0.9155 SSIM**. This is organized as a 7-phase HPC roadmap
(profiling, sharded inference, single-GPU efficiency, DDP, multi-node scaling,
experiments at scale, 3D). See "Direction: Fast-DDPM HPC Roadmap" below. The
source document is `Fast-DDPM HPC Roadmap.pdf`.

## Why Fast-DDPM

- Public, working code with a clear structure (`configs/`, `datasets/`,
  `models/`, `runners/`).
- Pretrained checkpoints available (Hugging Face `SebastianJiang/FastDDPM`) —
  lets us validate the pipeline via inference before spending training
  compute.
- Paper reports exact training hardware (4× A100 80GB node, batch size 16,
  400K iterations, ~26h for the super-resolution task) — gives a concrete
  budget to plan SLURM jobs against. (We run on Easley's L40S/H100, not the
  paper's A100s, so treat this as a rough time budget rather than an exact
  hardware match — see "Known technical constraint" below.)
- Reports PSNR/SSIM against ground truth for 3 tasks (Table I in the paper) —
  gives us an objective reproduction target instead of eyeballing outputs.
- Simplest architecture among the diffusion models surveyed in AIM (plain
  U-Net denoiser + DDPM/DDIM sampling) — no latent space, no cascaded
  GAN+diffusion stages, no video/temporal component.

## Known technical constraint (and how we resolved it)

Fast-DDPM pins Python 3.10.6 / PyTorch 1.12.1, which predates official
support for H100 (`sm_90`) and lacks compiled kernels for L40S (`sm_89`).
Resolution: build the environment on Easley using a modern PyTorch build
(**2.2.2**, cu121) that supports both L40S and H100. Confirmed working as of the environment-setup session (see
`docs/hpc_tutorial.md` §4 for the full recipe and the dependency conflicts
hit along the way — NumPy 2.x/torch ABI mismatch, opencv-python needing
NumPy ≥2 while torch needs <2).

**Consequence:** results won't be a bit-for-bit reproduction of the paper's
Table I (different torch version, different GPU architecture) — should land
close, but state this explicitly in any writeup rather than claiming exact
reproduction.

---

## Semester 1 — Reproduce and build HPC fluency

| Weeks | Goal | Deliverable / exit criteria | Status |
|---|---|---|---|
| 1–2 | Read DDPM fundamentals + Fast-DDPM paper closely; understand why 10 steps suffice (their step-selection scheme) | Method notes written: [fast_ddpm_theory.md](fast_ddpm_theory.md). Textbook references still to add |
| 3–4 | Get cluster fluency: SSH, git+GitHub auth, SLURM basics (`sbatch`/`srun`, interactive jobs, GPU requests) on Easley | First successful GPU job on Easley (`nvidia-smi` inside an `srun` allocation) | ✅ Done |
| 5–6 | Stand up the environment (conda) — using modern PyTorch 2.2.2, which supports both L40S and H100; get repo (fork + submodule) + one pretrained checkpoint + one dataset onto the cluster | **Inference smoke test**: generate a sample image from a pretrained checkpoint, single GPU, no training | ✅ Done — LDFDCT, full 3,501-image test set: **PSNR 37.46 / SSIM 0.9155** vs. paper's Table II `37.5 / 0.92`. Confirms pipeline correctness (checkpoint loading, data staging, sampling math, eval code) using the authors' weights — does **not** yet confirm our own training reproduces this (next milestone). |
| 7–9 | Training smoke test: train for a handful of iterations, confirm checkpoints land on scratch storage (not home), confirm resume-from-checkpoint works after a killed job | Working checkpoint/resume cycle | ✅ Done. Training loop runs (loss ~72,000 to a few hundred); batch 16 runs out of memory on the L40S, batch 8 works at ~0.51 s/step; checkpoints are ~1.7 GB with a ~35 s stall per save; resume continued from the saved step with the loss in range. |
| 10–13 | Full reproduction run on one task (pick one: multi-image super-resolution, low-dose CT denoising, or T1w→T2w translation) with our own PSNR/SSIM eval script | Numbers within reasonable range of Table I in the paper (see pivot caveat above) | ✅ Done: low-dose CT denoising, 37.457 dB / 0.9155 on the full test set (one run) |
| 14–16 | Write up Semester 1: reproduction results, environment/job scripts finalized, gaps encountered | Partial: tutorials and slides written; no report or poster in the repo |

## Semester 2 — Measure, speed up, scale, extend

**Proposed plan**, to be confirmed with the advisor. Weeks overlap because jobs wait in the queue.

| Weeks | Work | Done when |
|---|---|---|
| 1–2 | **Settle what is still open.** Repeat the 1-GPU and DDP runs to 100,000 steps with a second seed (about 9.6 h and 5.4 h of training). Finish DDP to 200,000 steps if not already scored. Run the repo copies of `hello_ddp.py` and `toy_grad_check.py`, and the parallel-inference notebook on a GPU. Ask the staff about multi-node jobs, GPU-hours, scratch purge and quota | We know how much two identical set-ups differ; staff answers are written down |
| 3–5 | **Phase 2, single-GPU efficiency:** bf16 (not fp16: early losses exceed its largest number), `channels_last`, `torch.compile`, data loading. Start the lightweight-model options | A seconds-per-step table, one change at a time, with a quality check |
| 6–7 | **Finish Phases 1 and 3:** full test set at 10, 5 and 2 steps across GPUs; DDP on 3 L40S | Merged scores match 1 GPU; 1, 2, 3 GPU speed-up curve |
| 8–9 | **Phase 4, multi-node:** first 1 GPU on each of 2 nodes, then more if the caps allow | The DDP checks pass across 2 nodes; efficiency per GPU reported |
| 8–11 | **Phase 5, experiments at scale:** step count and scheduler ablations as job arrays; add a validation pass | Ablation tables with PSNR and SSIM |
| 10–13 | **Phase 6 (3D) or one extension below.** Choose by week 6: there is not time for every option | Largest volume and time per step, or the chosen extension's results |
| 14–16 | **Write up:** final report, tutorial, remaining themes (distillation, 2D to 3D, interface, student datasets) | A new lab member can repeat the pipeline from a clean account |

Week 1 is first on purpose: later claims about speed against quality depend on knowing the run-to-run spread.

## Direction: Fast-DDPM HPC Roadmap

**Goal:** cut Fast-DDPM's training and inference time on Easley as far as
possible while keeping denoising quality at the reproduced 37.46 dB PSNR /
0.9155 SSIM. Each phase has a gate that must be met before the next phase
relies on it. Phases 1 and 2 can run side by side after Phase 0. Phase 6 needs
only Phase 3, so the 3D work can start before the scaling study finishes.

| Phase | What | Gate | Status |
|---|---|---|---|
| 0 | **Baseline and profiling** (findings so far: [phase0_findings.md](phase0_findings.md)). Inference baseline; short training runs at several batch sizes (seconds/step, images/s, `max_memory_allocated`); parameter count; `torch.profiler` split of data loading, forward, backward, optimizer, EMA; GPU utilization; L40S cards per node and partition limits. Changes no code. | Baseline table (time, throughput, memory, utilization) plus a profile showing where the time goes | ✅ Done. Known: inference ~3.6 s per batch of 16 (~16 min for 3,501 images); training ~0.51 s/step at batch 8; batch 16 runs out of memory in fp32; one node had 4 L40S. L40S batch-limit test done: ceiling is batch 14 (fp32), ~15.6 images/s flat from batch 4 to 14 (compute-bound), ~3.2 GB per image + ~2.7 GB fixed. H100 (batch 4 to 32): ~2.5x to 2.9x the L40S throughput, saturating at ~47 images/s from batch ~12; **ceiling is batch 33** (batch 34 and above run out of memory; 33 runs but about 1.7x slower, at the memory limit) (the cards hold >92 GiB, not 80 GB); the paper's batch 16 fits and 400,000 steps would take ~38 h on one H100 (computed). Profile done (H100, batch 16): 113.7M parameters; 0.338 s/step; backward 65%, forward 30%, EMA 3%, optimizer 1.5%, data wait 0%; GPU utilization 99%; gradient clipping never applied. Batch 33 profiled: backward 1.8x slower than linear (memory pressure, 7 allocator retries). Steady-state memory 44.1 GiB (first-steps peak 58.3 GiB, inflated by cuDNN benchmarking). **Phase 0 complete.** |
| 1 | **Sharded inference.** Add `--shard` / `--num_shards` (keep indices where `index % num_shards == shard`); per-image PSNR/SSIM to a CSV per shard; Slurm job array, one L40S each; merge from all 3,501 rows, not from per-shard averages; repeat at `--timesteps` 5 and 2 | Merged PSNR/SSIM equal to the single-GPU run (37.46 / 0.9155), wall-clock near 1/N | Partial: 1.98x on 2 L40S and 2.98x on 3, same scores, on the 355-image subset ([multi_gpu_results.md](multi_gpu_results.md)). Not run: full test set, 5 and 2 steps. **Semester 2, weeks 6–7** |
| 2 | **Single-GPU efficiency.** bf16 autocast, `channels_last`, `torch.compile`, data-loader tuning (`pin_memory`, `persistent_workers`, `prefetch_factor`, pre-converted data), then re-measure the largest batch that fits | Steps/s table for each optimization added one at a time, with no quality loss | Not started. **Semester 2, weeks 3–5** |
| 3 | **DDP training on one node.** Replace `DataParallel` in `sg_train` with `DistributedDataParallel` via `torchrun`; `DistributedSampler` with `set_epoch`; per-rank seeds; rank-0-only checkpointing, logging and folder deletion; keep strict checkpoint loading; decide batch semantics (16 global vs 16 per GPU) after settling the learning rate | Matching loss curves at 1, 2 and 4 GPUs (same global batch) and a measured speedup over the Phase 2 single-GPU run | Partial: on 2 GPUs, 1.79x (H100) and 1.88x (L40S); 32.02 dB against 32.49 dB at 100,000 steps, one run each ([ddp_tutorial.md](ddp_tutorial.md)). Not run: 3 L40S (the per-user cap rules out 4). **Semester 2, weeks 6–7** |
| 4 | **Multi-node training and scaling study.** `srun` + `torchrun` across nodes; NCCL all-reduce benchmark first; strong scaling (fixed global batch, 1, 2, 4, 8 GPUs) and weak scaling (fixed per-GPU batch); scaling efficiency = speedup / GPUs; profile compute vs. communication; project the paper's 400,000 iterations against its 26 h on 4 A100s | Strong- and weak-scaling plots with efficiency per GPU count and a stated point where more GPUs stop paying off | Not started; needs staff confirmation and a multi-node script. **Semester 2, weeks 8–9** |
| 5 | **Experiments at scale.** Learning rate 2e-4 vs 2e-5; step-count ablation (3, 5, 10, 50 steps) as a job array, evaluated with sharded inference; uniform vs non-uniform scheduler (Table V, denoising row); iteration cap; small validation pass | A from-scratch run reaching ~37.5 dB, plus the ablation tables, all produced on the parallel pipeline | Partly: learning rate settled (2e-5) and baseline reproduced. Ablations **Semester 2, weeks 8–11** |
| 6 | **3D and the memory wall.** `Conv2d` to `Conv3d`; find the largest crop and batch on one GPU; activation checkpointing; FSDP; spatial parallelism (stretch); latent-space diffusion (the paper's alternative) | For each technique, the largest volume trainable and its time per step | Not started. **Semester 2, weeks 10–13** (stretch) |

### Metrics recorded in every phase
Same columns for every run so results compare across phases:
time per training step (s, wall clock over 100+ steps after warm-up);
throughput (images/s, global batch / step time); peak GPU memory
(`torch.cuda.max_memory_allocated()`); GPU utilization (%); communication share
(%, from the profiler); scaling efficiency (speedup / GPUs); PSNR / SSIM (sharded
inference on the 3,501 test images); GPU-hours (GPUs x wall-clock hours).

### Additions after reviewing the roadmap against the code
These come from reading the Fast-DDPM source and our measurements, not from the
original roadmap document.
- **EMA and DDP.** `EMAHelper` in `models/ema.py` only unwraps `nn.DataParallel`.
  Under DDP the EMA weights would be stored under different names and
  checkpoints would stop loading. Unwrap both wrappers (Phase 3). **Done** (patch 0002).
- **Move the iteration cap earlier.** `n_iters` is never checked, and every
  benchmark phase needs a clean stop after N steps. Add a `--max_steps` stop in
  Phase 0 (we have been using `timeout`). Also add a flag to skip the
  always-saved step-1 checkpoint (it costs ~35 s). **Done** (patch 0001).
- **Atomic checkpoint saves** (write to a temp file, then rename) before long
  multi-GPU runs. `torch.save` overwrites in place, and we observed `ckpt.pth`
  lagging the newest numbered checkpoint after a kill. **Done** (patch 0001).
- **Batch 16 and 32 in Phase 0** do not fit in fp32 on one L40S. Record the
  out-of-memory result, then re-measure after bf16 in Phase 2.
- **`--timesteps 5` and `2`** (Phase 1) are checked to be subsets of the trained
  levels (0, 99, 199, ..., 999): they sample {0, 199, 399, 599, 799, 999} and
  {0, 499, 999}. Other counts, such as 20, are not subsets and would not be a
  fair test of the pretrained checkpoint.
- **Interconnect (Phase 4).** Measured: two L40S talk over PCIe, two H100 over NVLink.
  The model has 113.7M parameters (measured), so each all-reduce moves about 455 MB in fp32.
- **GPU topology (confirmed by `sinfo`).** An H100 node has only 2 GPUs, so
  single-node DDP on H100 tops out at 2 GPUs and a 4-GPU H100 run needs 2 nodes.
  An L40S node has 4 GPUs, so single-node DDP can use 4 L40S. Phase 3 on H100 is
  therefore 2-GPU; Phase 4 starts at 4 GPUs there. **Update 2026-11-21: the per-user GPU caps
  change this.** One user may hold at most **2 H100** (`h100`) or **3 L40S** (`l40s`) at a time,
  and only **1 GPU** on `interactive`, so the 1/2/4/8-GPU scaling study cannot be run on the
  non-preemptible partitions as written. What fits: 1 and 2 H100; 1, 2 and 3 L40S; a 2-node job with
  one GPU per node (untested); and, if the staff raise the cap or `scavenger` allows it, more.
- **3D data (Phase 6).** The processed LDFDCT folders are named like
  `C227_216_fd.png` (case, slice). Consecutive slices per patient could be
  stacked into pseudo-volumes without new downloads. Not yet checked: whether
  every slice of each case is present.

### Open questions and risks
- **Learning rate:** settled at **2e-5** (2026-11-03). The authors' checkpoint stores an
  Adam optimizer with lr 2e-5, matching the repo config, and a 10,000-step test at batch 16
  favored it (PSNR 20.14 vs 14.55 dB for the paper's 2e-4). Details in
  [run_options_and_bounds.md](run_options_and_bounds.md) section 3.
- **Training loss does not track quality.** A 10,000-step model and the authors'
  500,000-step model have the same loss (about 3,300) but score 14 to 20 dB against 37.5 dB.
  Monitor PSNR/SSIM on held-out data, not loss.
- **Easley capacity:** non-preemptible GPUs are 12 L40S (3 nodes x 4) and 8 H100
  (4 nodes x 2); all 36 L40S are reachable only through preemptible `scavenger`.
  Per-user caps (confirmed 2026-11-21): 2 H100, 3 L40S, 1 on `interactive`. Still unknown:
  whether multi-node jobs are allowed on the GPU partitions. These decide how far Phase 4 can go.
- **Queue time:** multi-GPU and multi-node jobs may wait much longer than
  single-GPU ones. Keep smoke tests on `interactive` and budget queue time.
- **Batch size vs quality:** a larger global batch speeds training but can change
  results; any change from the paper's 16 needs its own quality check.
- **Reproducibility:** bf16 and `torch.compile` change numerics slightly. Fix
  seeds and compare against the fp32 baseline, not against exact numbers.
- **Storage:** sharded outputs, checkpoints from many runs and pre-converted data
  all land on scratch. The scratch quota is **100 GiB per group** (confirmed 2026-11-10; the baseline run alone hit it), so plan pruning or ask staff for more before Phase 5.

## Additional extension options (after the HPC roadmap)

Pick based on how the phases above land; suggested order:

1. **Scaling / hardware study.** Largely covered by Phase 4. What remains as an
   add-on is the H100 comparison: **L40S vs. H100** (both on Easley). The Semester 1 environment already supports both
   architectures — this is mostly a matter of re-running the same config with
   `--gres=gpu:h100:1` and comparing throughput/time-to-convergence.
   Independent of any ML novelty — a legitimate systems contribution on its
   own, and reuses everything built in Semester 1.
2. **New dataset.** Apply Fast-DDPM to a modality/dataset not in the original
   paper, e.g. CUBS carotid ultrasound
   ([source](https://data.mendeley.com/datasets/m7ndn58sv6/1)). Requires
   writing a new `Dataset` class + config (see tutorial's "Adding a new
   dataset" section).
3. **Comparative-methods study.** Bring in
   [GDM-VE](https://github.com/mirthAI/GDM-VE) (latent-space geodesic
   diffusion) on the same dataset/task and compare quality-vs-compute against
   Fast-DDPM's pixel-space approach — same problem domain, different core
   mechanism, so it's an apples-to-apples comparison rather than a fresh
   start.

Final deliverable: consolidated report covering reproduction + chosen
extension, plus a finished cluster tutorial (see `docs/hpc_tutorial.md`) that
would let a new lab member repeat the whole pipeline from a clean account.

## Project themes checklist

Themes the project should cover to round it out. Ticked items are done; the others say what is left and
when it is planned (weeks refer to the Semester 2 plan).

### HPC usage
- [ ] **Permanent vs. temporary data storage** — partial. Known: data and checkpoints live on scratch
      (100 GiB per group), code and docs in Git, home has 100 GB soft. Open: scratch purge policy (ask, week 1).
- [ ] **Allocation** — partial. Known: at most 2 H100 or 3 L40S at once; no GPU-hour cap set in SLURM.
      Open: any allocation outside SLURM, queue priority (ask, week 1).
- [x] **SLURM** — `srun`, `sbatch`, partitions, GPU requests, job arrays, dependency chains and
      checkpoint/resume are all used and documented.
- [ ] **Exploit HPC / change parameters for optimization (needs HPC)** — partial. Done: batch-size and
      learning-rate arrays, multi-GPU inference and DDP. Left: `--timesteps`, `--scheduler_type` and model
      width sweeps (weeks 8–11).
- [ ] **Find the limits** — partial. Found: batch 14 on L40S, 33 on H100; GPU caps; scratch quota.
      Left: maximum image size and 3D limits (weeks 10–13).
- [x] **Demonstrate setup for experiment** — tutorials, SLURM scripts, environment recipe and slides.

### Training and models
- [ ] **Something that trains quickly** — partial. Done: 10-step design, DDP on 2 GPUs (1.79x on H100).
      Left: single-GPU efficiency (weeks 3–5).
- [x] **Training vs. inference** — both measured: inference about 3.6 s per batch of 16; training
      0.342 s per step (H100, batch 16), with a memory and time profile in [phase0_findings.md](phase0_findings.md).
- [ ] **Distillation processes** — not started (weeks 14–16). Interpreted as step-count distillation;
      confirm the intended meaning.
- [ ] **Lightweight models and lightweight training** — not started (weeks 3–5): smaller `ch`/`ch_mult`,
      fewer iterations, mixed precision.
- [ ] **Expose the common pieces (saving and loading models)** — partial. Checkpoint contents, resume and
      DDP loading are described in [ddp_tutorial.md](ddp_tutorial.md) section 8. Left: one short write-up (week 14).
- [ ] **What it takes to go from 2D to 3D** — partial. Outline in the code notes
      ([fast_ddpm_code_notes.pdf](fast_ddpm_code_notes.pdf)). Left: measured limits (weeks 10–13).
- [ ] **Validation and training loss graphs** — partial. Training loss graphs done (`scripts/plot_loss.py`,
      `scripts/compare_loss.py`). The code has no validation loop (`validation_freq` is 5,000,000,000):
      add one (weeks 8–11).

### Deliverables
- [ ] **Write the tutorial and balance it with innovation** — partial: tutorials written; innovation
      direction to be chosen by week 6.
- [x] **Share the struggles in the tutorial** — troubleshooting log and "what we got wrong" sections.
- [x] **Inference mode in Google Colab / interface with Colab** — the viewer notebook ran on a Colab T4
      ([jupyter_notebooks.md](jupyter_notebooks.md)).
- [ ] **Image datasets on students' own computers** — not started (weeks 14–16). The Colab notebook already
      accepts an uploaded zip of image pairs.
- [ ] **Implement an interface** — not started beyond the viewer notebook; decide the form (weeks 14–16).

## Open decisions to revisit

- [x] First task: low-dose CT denoising (reproduced).
- [x] ~~SLURM partition/QOS names~~ — confirmed: `h100` (4 nodes x 2 H100) and
      `l40s` (3 nodes x 4 L40S), both 2-day; `interactive` (4hr); `debug` (1hr);
      `scavenger` (2-day, preemptible). `general` is CPU-only. Gres names
      `gpu:l40s:4` and `gpu:h100:2` per node confirmed by `sinfo`.
- [x] H100 access: partition `h100`, gres `gpu:h100`, 2 per node and per user, H100 NVL joined by NVLink.
- [ ] Extension after the HPC roadmap (H100 comparison vs. new dataset vs.
      GDM-VE comparison) — choose by week 6 of Semester 2.
- [x] ~~Learning rate: 2e-4 (paper) or 2e-5 (config)?~~ — **2e-5**: stored in the
      authors' checkpoint optimizer (step 500,000, batch 16 inferred from 13,211 pairs /
      826 steps per epoch) and better in our 10,000-step test. See `run_options_and_bounds.md`.
- [x] Baseline pass/fail thresholds (proposed: full test set PSNR >= 37.15 and SSIM >= 0.910; the
      25 dB early-stop at 50,000 steps proved too crude and is superseded by a slope rule).
      **Met:** the from-scratch baseline scored 37.457 dB / 0.9155 on the full test set.
      Not formally confirmed by the project owner.
- [x] Baseline length: 500,000 steps (the authors' checkpoint) rather than the paper's
      stated 400,000; took about 48.6 H100-hours, run as chained 125,000-step jobs (one crashed on
      the scratch quota and was restarted from step 350,000).
- [ ] GPU allocation: ask the staff in week 1 (any GPU-hour allocation, multi-node jobs, raising the caps).
      Known caps: 2 H100, 3 L40S, 1 on `interactive`.
- Reference notes: see `docs/easley_cluster_notes.md` for partitions, QOS
      limits, storage layout, measured numbers and the commands behind each.
- [x] Scratch quota: 100 GiB per group, confirmed 2026-11-10 (the baseline hit it). [ ] Purge policy still unknown (checkpoints are ~1.7 GB each).
