# Tiny DDP example: check that 2 GPUs give the right gradient

A small, self-contained example of multi-GPU training with PyTorch DistributedDataParallel (DDP). It runs in
a few minutes on 2 GPUs and needs no data, no checkpoint and no Fast-DDPM code. Read this first, then see
how the same idea is applied to the real model in [ddp_tutorial.md](ddp_tutorial.md).

**Slides:** [DDP on a tiny model](../slides/Tiny_DDP_example.pptx) (PowerPoint, 9 slides) walks through
this page.

**The question it answers:** when 2 GPUs each take half of a batch, is the gradient DDP produces the same
as the gradient from one GPU with the whole batch?

## What it shows, and what it does not

| It shows | It does not show |
|---|---|
| Two processes can start, one per GPU, and exchange data | Anything about speed |
| DDP's averaged gradient equals the one-batch gradient when each GPU gets the same number of images | Image quality |
| The test can catch a wrong answer: an uneven split (6 and 2 images) fails | That Fast-DDPM itself is correct under DDP (see [ddp_tutorial.md](ddp_tutorial.md), section 7) |

## The files

| File | Path on Easley |
|---|---|
| [scripts/hello_ddp.py](../scripts/hello_ddp.py) | `~/ECE_551_problems_ML/scripts/hello_ddp.py` |
| [scripts/toy_grad_check.py](../scripts/toy_grad_check.py) | `~/ECE_551_problems_ML/scripts/toy_grad_check.py` |

You need the repo in your Easley home folder and the `fastddpm` conda environment
([hpc_tutorial.md](hpc_tutorial.md)). The commands use full paths, so you can submit them from any folder.
Output files go to your home folder.

```bash
cd ~/ECE_551_problems_ML && git pull
```

## The idea

1. Each GPU gets its own share of the batch and computes its own gradient.
2. DDP averages the gradients over the GPUs, so every GPU ends up with the same average.
3. Every GPU makes the same update, so the copies of the model stay identical.

The check compares that average with the gradient from all 8 images on one GPU.

## Part 1: two processes, one per GPU (`hello_ddp.py`)

Each process holds a number (1 and 2), and they add their numbers together with `all_reduce`.

```bash
sbatch --partition=l40s --gres=gpu:l40s:2 --time=00:05:00 --output=$HOME/hello_ddp-%j.out --wrap='source ~/.bashrc; conda activate fastddpm; torchrun --standalone --nproc_per_node=2 ~/ECE_551_problems_ML/scripts/hello_ddp.py'
```

When the job has left `squeue --me`:

```bash
cat "$(ls -t ~/hello_ddp-*.out | head -1)"
```

Expected (the node name may differ, and the lines may come in another order):

```text
rank 0/2 local_rank 0 host easley056 gpu cuda:0
rank 1/2 local_rank 1 host easley056 gpu cuda:1
rank 1: got 3.0, expected 3.0
rank 0: got 3.0, expected 3.0
```

A warning that `torchrun` set `OMP_NUM_THREADS` to 1 is normal.

## Part 2: is the gradient the same? (`toy_grad_check.py`)

The script builds 8 random images and a small model, the same on every GPU (the shared seed is deliberate).
It computes the reference gradient from all 8 images without DDP, then each GPU takes its share and runs it
through the model wrapped in DDP. It prints `PASS` if the largest relative difference is below `1e-9`.

The model uses 64-bit numbers, so rounding is tiny and a real mistake stands out. Its loss is Fast-DDPM's:
add the squared errors over each image's pixels, then average over the images.

Predict `PASS` or `FAIL` for each split, then run both: `4,4` (4 images per GPU) and `6,2`.

```bash
sbatch --partition=l40s --gres=gpu:l40s:2 --time=00:05:00 --output=$HOME/grad_check-%j.out --wrap='source ~/.bashrc; conda activate fastddpm; torchrun --standalone --nproc_per_node=2 ~/ECE_551_problems_ML/scripts/toy_grad_check.py 4,4; torchrun --standalone --nproc_per_node=2 ~/ECE_551_problems_ML/scripts/toy_grad_check.py 6,2'
```

```bash
cat "$(ls -t ~/grad_check-*.out | head -1)"
```

Expected (job 1470665 on `easley056`; the tiny numbers in the first two lines are rounding and may differ
slightly):

```text
rank 0: images 0 to 3 | largest relative gradient difference 2.3e-16 | PASS
rank 1: images 4 to 7 | largest relative gradient difference 2.5e-16 | PASS
rank 1: images 6 to 7 | largest relative gradient difference 4.1e-01 | FAIL
rank 0: images 0 to 5 | largest relative gradient difference 4.1e-01 | FAIL
```

### Why `6,2` is supposed to fail

Let `L0` and `L1` be each GPU's loss, averaged over its own images.

| | Weights |
|---|---|
| Whole batch of 8 with a 6 and 2 split | (6/8)·L0 + (2/8)·L1 |
| DDP's equal average | (1/2)·L0 + (1/2)·L1 |

DDP gives each GPU an equal vote, so each of the 2 images counts 3 times as much as one of the 6. With 4 and
4, every image gets 1/2 × 1/4 = 1/8, the same as in the whole batch. Nothing crashes with an uneven split: it
trains on the wrong gradient. That is why we check.

## Where this has been run

| Item | Status |
|---|---|
| Part 1 and Part 2, 2 L40S | **run** (Part 2 as job 1470665), from copies of the scripts outside the repo |
| The repo copies of both scripts | **not yet run on Easley**; the Part 2 copy gave the expected results in a CPU test |
| Part 2 uses a tiny model | it does **not** show that Fast-DDPM is correct under DDP |

## Next: the real model

The same checks on Fast-DDPM's U-Net (113.7 million weights), then training, saving, resuming, speed and image
quality, are in [ddp_tutorial.md](ddp_tutorial.md) (sections 5 to 10) and
[multi_gpu_results.md](multi_gpu_results.md).
