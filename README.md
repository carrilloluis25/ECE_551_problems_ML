# ECE_551_problems_ML

Two-semester project: reproducing and extending **Fast-DDPM**, a fast diffusion
model for medical image-to-image generation, on the UNM Alliance HPC cluster
(Easley). A second goal is to document the whole process as a tutorial so the
experiments can be replicated by others on the same cluster.

## Background

- Source list of models and datasets: [pattichis/AIM](https://github.com/pattichis/AIM)
- Base model: [Fast-DDPM](https://github.com/mirthAI/Fast-DDPM) (Jiang et al., JBHI 2025)
  - Trains and samples with 10 diffusion time steps instead of 1,000.
  - Three tasks: CT denoising (LDFDCT), T1w-to-T2w MRI translation (BRATS),
    multi-image MRI super-resolution (PMUB).
- Why this model: working public code, pretrained checkpoints, published
  benchmark numbers to reproduce, and the simplest architecture of the
  diffusion models surveyed in AIM (plain U-Net denoiser).

## Goals

1. Reproduce Fast-DDPM's published results on our own cluster environment.
2. Build a reusable HPC workflow (environment, SLURM scripts, checkpoint/resume).
3. Make Fast-DDPM training and inference as fast as possible on Easley while
   holding quality at the reproduced 37.46 dB PSNR / 0.9155 SSIM. This is a
   7-phase HPC roadmap (profiling, sharded inference, single-GPU efficiency, DDP,
   multi-node scaling, experiments at scale, 3D):
   [docs/ROADMAP.md](docs/ROADMAP.md).
4. Write a tutorial that lets a new lab member repeat the pipeline from a clean
   account: [docs/hpc_tutorial.md](docs/hpc_tutorial.md) (full) and
   [docs/hpc_quickstart.md](docs/hpc_quickstart.md) (one page).

**Slides:** [Fast-DDPM on Easley](slides/Fast-DDPM_on_Easley.pptx) (PowerPoint,
28 slides) walks through our runs from a fresh clone to DDP training.

**Tiny DDP example:** [docs/tiny_ddp.md](docs/tiny_ddp.md) is a short, self-contained start on multi-GPU
training. It runs in minutes on 2 GPUs and checks that DDP computes the same gradient as one GPU.
Its slides: [DDP on a tiny model](slides/Tiny_DDP_example.pptx) (PowerPoint, 9 slides).

## Compute environment

| Item | Value |
|---|---|
| Cluster | Easley (UNM Alliance HPC) |
| GPUs used so far | NVIDIA L40S (46 GB) and H100 NVL (about 94 GB) |
| H100 usage | Batch-size test, learning-rate test, loss probe; the baseline run is in progress |
| Python / PyTorch | 3.10.6 / 2.2.2 (cu121), conda env `fastddpm` |
| Scheduler | SLURM. GPU partitions: `h100` (4 nodes x 2 H100) and `l40s` (3 nodes x 4 L40S); `interactive` (4 h, 1 node per user), `debug`, `scavenger`. `general` is CPU-only |
| Scratch | `~/carc-scratch` (data and checkpoints live here, not in the repo) |

The paper pins PyTorch 1.12.1 on A100s. That version has no kernels for L40S or
H100, so this project uses PyTorch 2.2.2. Details and the dependency fixes this
required are in the tutorial. Scheduler limits, storage layout and measured
numbers are in [docs/easley_cluster_notes.md](docs/easley_cluster_notes.md). To
choose how to run a given task and see what limits apply, start from
[docs/run_options_and_bounds.md](docs/run_options_and_bounds.md). The Phase 0 baseline table and what it implies for
multi-GPU work are in [docs/phase0_findings.md](docs/phase0_findings.md). How the code uses several GPUs today
(`DataParallel`) and what DDP with `torchrun` would add is in
[docs/multi_gpu_background.md](docs/multi_gpu_background.md). The measured multi-GPU inference and training
results are in [docs/multi_gpu_results.md](docs/multi_gpu_results.md). A hands-on start on DDP (checking which GPUs a job used, gradient checks, data splitting, the training patch and
DDP timing) is in
[docs/ddp_tutorial.md](docs/ddp_tutorial.md). Looking at the model's output in a notebook, on Colab or
Easley JupyterHub (kernel setup, server profiles, troubleshooting), is in [docs/jupyter_notebooks.md](docs/jupyter_notebooks.md) and, with the generic kernel recipe,
[docs/easley_pytorch_setup.txt](docs/easley_pytorch_setup.txt).

## Status

| Milestone | Status |
|---|---|
| Cluster access, SSH/git auth, repo and Fast-DDPM fork added as submodule | Done |
| Conda environment working on L40S | Done |
| Inference reproduction (LDFDCT, pretrained checkpoint, full test set) | Done |
| Training smoke test (loop runs, checkpoints save) | Done: batch 8 at ~0.51 s/step; batch 16 runs out of memory on the L40S |
| Resume-from-checkpoint test | Done: continued from the saved step, loss in range |
| Batch-size limit test (L40S) | Done: limit is batch 14 in fp32; ~15.6 images/s at every batch size. H100 trains ~2.5x to 2.9x faster (~47 images/s) and fits the paper's batch 16 (no out-of-memory up to 32) |
| Learning-rate test (10,000 steps, batch 16, H100) | Done: **2e-5** (20.14 dB) beat 2e-4 (14.55 dB); the authors' checkpoint also stores 2e-5 |
| Authors' checkpoint inspected | Done: step 500,000, batch 16 inferred, same training loss as our short runs (loss does not track quality) |
| HPC roadmap phases 0-6 | Phase 0 done; Phases 1 (sharded inference) and 3 (DDP) partly done; Phases 2 and 4-6 planned for Semester 2 ([roadmap](docs/ROADMAP.md)) |
| Full training reproduction | Done: 500,000 steps on one H100, 37.46 dB / 0.9155 on the full test set (one run) |
| Extension (new dataset / hardware comparison / GDM-VE) | To be chosen in Semester 2 |

### Results

| Experiment | PSNR | SSIM | Paper (Table II) |
|---|---|---|---|
| LDFDCT inference, pretrained checkpoint, 3,501 test images | 37.46 | 0.9155 | 37.5 / 0.92 |
| LDFDCT trained from scratch on Easley, 10,000 steps, lr 2e-5 (stride-10 subset) | 20.14 | 0.4360 | 37.5 / 0.92 |
| LDFDCT trained from scratch on Easley, 10,000 steps, lr 2e-4 (stride-10 subset) | 14.55 | 0.3669 | 37.5 / 0.92 |
| LDFDCT trained from scratch on Easley, 100,000 steps, 1 GPU (stride-10 subset) | 32.49 | 0.8144 | 37.5 / 0.92 |
| LDFDCT trained from scratch on Easley, 100,000 steps, DDP on 2 H100 (stride-10 subset) | 32.02 | 0.8043 | 37.5 / 0.92 |
| LDFDCT trained from scratch on Easley, 500,000 steps, 1 GPU, 3,501 test images | 37.46 | 0.9155 | 37.5 / 0.92 |
| Other tasks (BRATS, PMUB) | not run | not run | see paper |

The inference result validates the pipeline (checkpoint loading, data staging,
sampling, evaluation) using the authors' weights. Our own 500,000-step run reaches
the same score on this task.

## Repository layout

```
ECE_551_problems_ML/
├── README.md
├── slides/Fast-DDPM_on_Easley.pptx  # slide show of our runs (PowerPoint)
├── slides/Tiny_DDP_example.pptx     # slides for the tiny DDP example (PowerPoint)
├── docs/
│   ├── ROADMAP.md              # plan, 7-phase HPC roadmap, themes checklist, open decisions
│   ├── hpc_tutorial.md         # full cluster setup, workflow, troubleshooting log
│   ├── hpc_quickstart.md       # one-page version of the tutorial
│   ├── easley_cluster_notes.md # partitions, QOS limits, storage, measured numbers
│   ├── slurm_first_script.md   # your first SLURM script, for an L40S or an H100
│   ├── run_options_and_bounds.md # how to run each kind of task, limits, results so far, baseline plan
│   ├── multi_gpu_background.md # DataParallel today vs DDP/torchrun: how each works, what DDP adds
│   ├── multi_gpu_results.md    # measured speed-ups: sharded inference, DataParallel and DDP training, the cudnn.benchmark finding
│   ├── tiny_ddp.md             # the tiny DDP example: hello test and gradient check on 2 GPUs (scripts/hello_ddp.py, toy_grad_check.py)
│   ├── ddp_tutorial.md         # DDP steps 1-6: checking GPUs, gradient checks, data splitting, the training patch, timing, training
│   ├── jupyter_notebooks.md    # the notebooks on Colab and Easley JupyterHub: kernel setup, GPU profiles, problems
│   ├── easley_pytorch_setup.txt # Jupyter kernels (torch_0, fastddpm), hub GPU profiles, the Colab/hub notebooks, problems
│   ├── images/                 # expected-output screenshots and result figures used in the docs
│   ├── images_src/build_images.py # regenerates them (stdlib + headless Chrome) from real output text and docs/results/
│   ├── results/                # evaluation CSVs copied from the cluster (feed the PSNR/SSIM figure)
│   ├── fast_ddpm_theory.md     # theory notes on the paper
│   ├── fast_ddpm_code_notes.pdf    # 24-slide code walkthrough
│   └── code_notes_src/build.py     # generates the slides
├── slurm/
│   ├── ldfdct_smoke_test.sh        # inference run on the full LDFDCT test set
│   ├── ldfdct_train_smoke.sh       # short training run
│   ├── ldfdct_train_resume.sh      # resume test (same run plus --resume_training)
│   ├── bs_limit_test.sh            # batch-size limit job array
│   ├── lr_test.sh                  # learning-rate test (2-task array)
│   ├── eval_checkpoints.sh         # PSNR/SSIM of training checkpoints
│   ├── hello_gpu.sh / hello_torch.sh # the simplest GPU jobs (see docs/slurm_first_script.md)
│   ├── verify_gpus.sh              # shows partition, node and which GPUs a 1- or 2-GPU job really uses
│   ├── ddp_grad_check.sh           # GPU check 1: real-model gradient, 1 GPU vs DDP on 2
│   ├── ddp_train_check.sh          # GPU checks 2 and 3: short DDP run, resume, inspect what was saved
│   ├── ddp_bench.sh                # DDP seconds per step, cudnn.benchmark on and off
│   ├── ddp_train.sh                # long DDP training on 2 H100, to compare with the baseline
│   ├── authors_loss_probe.sh       # training loss of the authors' checkpoint
│   ├── baseline_train.sh           # one 125,000-step chunk of the baseline
│   └── submit_baseline.sh          # queues the chunks and evaluations
├── patches/0001-training-controls.patch  # --max_steps, --no_first_ckpt, atomic checkpoints
├── patches/0002-ddp-training.patch       # DDP training under torchrun (after 0001)
├── scripts/plot_loss.py            # loss curves from a run's stdout.txt
├── scripts/hello_ddp.py            # smallest torchrun program (docs/ddp_tutorial.md)
├── scripts/toy_grad_check.py       # DDP gradient vs one-batch gradient on a tiny model
├── scripts/verify_gpus.py          # which physical GPU each process uses (run with slurm/verify_gpus.sh)
├── scripts/sampler_check.py        # how DistributedSampler splits the data (login node, no GPU)
├── scripts/ddp_grad_check_fastddpm.py    # GPU check 1 script (run with slurm/ddp_grad_check.sh)
├── scripts/check_ddp_checkpoint.py       # did a DDP run save and resume correctly?
├── scripts/compare_loss.py         # average training loss of two runs, step for step
├── notebooks/fast_ddpm_viewer.ipynb      # image viewer for Colab / Easley JupyterHub
├── notebooks/fast_ddpm_parallel_inference.ipynb  # inference on 1+ GPUs: batch split, sharding, merge check, scaling plots
└── fast-ddpm/              # git submodule: our fork of mirthAI/Fast-DDPM
```

Datasets, checkpoints, and run outputs are stored on scratch, not in this repo.

## Quick start

Full instructions are in [docs/hpc_tutorial.md](docs/hpc_tutorial.md). Short version:

```bash
git clone --recurse-submodules git@github.com:carrilloluis25/ECE_551_problems_ML.git
conda create -n fastddpm python=3.10.6 -y
conda activate fastddpm
# install pinned dependencies: see tutorial section 4
sbatch slurm/ldfdct_smoke_test.sh
```

## Notes

- Fast-DDPM's configs ship with batch sizes tuned for an 80 GB A100. They were
  lowered for the L40S (for example `sampling_fid.batch_size` 128 to 16).
- Adding a new dataset means editing several `if/elif` dispatch points in the
  Fast-DDPM code. The exact locations are in the tutorial.

## Open questions

- **Run-to-run variation:** each result comes from one run.
- **Multi-node jobs, GPU-hour allocation and scratch purge policy on Easley:** ask the CARC staff.
- **Extension after the HPC roadmap:** to be chosen in Semester 2.
- **Advisor / course deliverable format:** to be confirmed.

Settled: the learning rate is **2e-5** (stored in the authors' checkpoint, and better than 2e-4 in our test).
The plan for the rest is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Acknowledgements

Fast-DDPM code and checkpoints by Jiang et al. (mirthAI). Model and dataset
index from Prof. Marios S. Pattichis's AIM repository.
