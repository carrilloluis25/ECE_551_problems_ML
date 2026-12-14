# Multi-GPU results: inference and training baselines

What happens to Fast-DDPM's speed when it gets more than one GPU, measured on Easley. Background on the
two methods (`DataParallel` and `DistributedDataParallel`) is in
[multi_gpu_background.md](multi_gpu_background.md). Every number is marked **measured**, **computed**
(arithmetic on measured numbers) or **unverified**. Each setting was run **once**, so small differences
between runs are not meaningful.

## 1. Summary

| Workload | Method | GPUs | Speed-up over 1 GPU |
|---|---|---|---|
| Inference, 355 images (L40S) | one process per GPU, test set split into shards | 2 | **1.98x** |
| Inference, 355 images (L40S) | same | 3 | **2.98x** |
| Training, batch 12 (L40S) | `DataParallel` as the code ships it | 2 | **0.45x** (2.2x slower) |
| Training, batch 12 (L40S) | `DataParallel`, `cudnn.benchmark` off | 2 | **1.56x** |
| Training, batch 16 (H100) | `DataParallel` as the code ships it | 2 | **0.32x** (3.1x slower) |
| Training, batch 16 (H100) | `DataParallel`, `cudnn.benchmark` off | 2 | **1.29x** |
| Training, batch 12 (L40S) | DDP with `torchrun` (section 6) | 2 | **1.88x** |
| Training, batch 16 (H100) | DDP with `torchrun` (section 6) | 2 | **1.79x** |

**Quality:** after 100,000 steps on 2 H100, DDP scored 32.02 dB against 32.49 dB on 1 GPU, one run each
(section 6.1).

## 2. Words used
- **Speed-up**: (time on 1 GPU) / (time on N GPUs). Above 1 is faster. **Efficiency**: speed-up / N.
- **Shard**: with N GPUs, GPU k takes the images whose position in the sorted list leaves remainder k when
  divided by N.
- **Global batch**: images per training step over all GPUs together. It was kept the same for 1 and 2 GPUs
  (*strong scaling*), so 2 GPUs get half each.
- **Sampling time**: time spent denoising. It excludes start-up (libraries, checkpoint, images) and scoring.
- **`cudnn.benchmark`**: a PyTorch setting that lets the GPU library try several convolution methods and keep
  the fastest. `fast_ddpm_main.py` turns it on.

## 3. How GPUs are allocated
1. `#SBATCH --nodes=1` and `#SBATCH --gres=gpu:l40s:2` request the cards. **This is what allocates them.**
2. Slurm sets `CUDA_VISIBLE_DEVICES`, so the job sees only its own cards.
3. The inference script counts them (`nvidia-smi -L`) and runs `torchrun --nproc_per_node=<count>`.
4. `torchrun` starts one process per GPU and gives each `RANK`, `LOCAL_RANK` and `WORLD_SIZE`; each process
   picks its card with `torch.cuda.set_device(LOCAL_RANK)`.

For training with `DataParallel` there is no `torchrun`: one process sees all the allocated cards and the
existing wrapper in `sg_train` splits each batch.

Per-user caps: 3 L40S or 2 H100. All results here are on **one node**.

**How the cards are connected** (`nvidia-smi topo -m`, measured):

| Cards | Entry | Meaning |
|---|---|---|
| 2 L40S (`easley055`) | `NODE` | traffic goes over PCIe; no NVLink |
| 2 H100 (`easley052`) | `NV12` | joined by NVLink |

## 4. Inference
[slurm/infer_multi_gpu.sh](../slurm/infer_multi_gpu.sh) runs
[scripts/parallel_infer.py](../scripts/parallel_infer.py). It uses the fork's model and PSNR code without
changing the fork. Settings: the authors' checkpoint, every 10th test slice (355 images), 10 sampling steps,
8 images per GPU per model call, L40S. All three runs used node `easley055` (measured).

| GPUs | Sampling time | Images/s | Speed-up | Efficiency | PSNR | SSIM | Whole job | Slowest start-up |
|---|---|---|---|---|---|---|---|---|
| 1 | 76.9 s | 4.62 | 1.00x | 1.00 | 37.4805 | 0.91543 | 108 s | 19.3 s |
| 2 | 38.8 s | 9.14 | 1.98x | 0.99 | 37.4805 | 0.91543 | 53 s | 6.9 s |
| 3 | 25.8 s | 13.74 | 2.98x | 0.99 | 37.4804 | 0.91543 | 38 s | 4.9 s |

**Why it scales:** the processes never exchange data while sampling.

**Quality:**
- Each image gets its starting noise from a generator seeded by its id, so it is the same on any number of
  GPUs. With 2 GPUs no image's PSNR differed from the 1-GPU run at 4 decimals; with 3 the largest
  difference was 0.0015 dB (cause not established).
- The repo's own evaluation of the same checkpoint on the same subset gave 37.4642 / 0.9153; this script gave
  37.4805 / 0.9154. The two draw noise differently, which is the likely reason (**unverified**).

**Whole-job time is not a scaling result.** Whole job minus sampling was about 31, 14 and 12 s for 1, 2 and 3
GPUs, and 59 s in an earlier 32-image test (computed). Start-up fell with each run on the same node, which
fits file caching (**unverified**). Because the 1-GPU run paid the most, whole-job ratios (2.0x and 2.8x)
flatter the extra GPUs. Quote the sampling speed-up.

## 5. Training with `DataParallel`
[slurm/scaling_bench.sh](../slurm/scaling_bench.sh) times the real training loop: 300 steps, median seconds
per step after step 30, no mid-run checkpoint saves. All runs finished with `status=OK`. The batch differs
between cards because 16 does not fit on one L40S (the ceiling is 14), so compare each card only with itself.

| Card, global batch | `cudnn.benchmark` | GPUs | s/step | Images/s | Peak memory per GPU (MiB, `nvidia-smi`) | Median utilization |
|---|---|---|---|---|---|---|
| L40S, 12 | on | 1 | 0.762 | 15.7 | 40,793 | 100% |
| L40S, 12 | on | 2 | 1.704 | 7.0 | 21,885 / 20,099 | 88% / 85% |
| L40S, 12 | off | 1 | 0.781 | 15.4 | 39,569 | 100% |
| L40S, 12 | off | 2 | **0.501** | 24.0 | 19,947 / 19,401 | 97% / 87% |
| H100, 16 | on | 1 | 0.342 | 46.8 | 52,743 | 98% |
| H100, 16 | on | 2 | 1.059 | 15.1 | 39,735 / 44,075 | 100% / 100% |
| H100, 16 | off | 1 | 0.345 | 46.4 | 51,561 | 98% |
| H100, 16 | off | 2 | **0.268** | 59.7 | 28,109 / 27,583 | 62% / 44% |

- L40S, same setting (off): 0.781 / 0.501 = **1.56x**, efficiency 0.78. Best 1-GPU run against best 2-GPU run:
  0.762 / 0.501 = **1.52x** (computed).
- H100, same setting (off): 0.345 / 0.268 = **1.29x**, efficiency 0.64. Best against best: 0.342 / 0.268 =
  **1.28x**. Against the shipped 2-GPU run, turning the setting off is 3.95x faster (1.059 / 0.268) (computed).
- Time on 2 GPUs beyond half the 1-GPU time (setting off, computed): about 110 ms on L40S and 96 ms on H100.
  The two are similar, but that is 22% of the L40S step and 36% of the faster H100 step. A cost of
  `DataParallel` that does not shrink with a faster card would explain the H100's lower speed-up, and its low
  utilization fits that too (**unverified**: the H100 was not profiled).
- Turning the setting off cost 2.5% on 1 L40S and 0.9% on 1 H100 (computed). With one run each, the H100
  figure is about the size of the 0.7% node-to-node spread measured earlier.
- Ceilings with a fixed global batch: about 2.0x on L40S (computed from throughput that is flat in batch size,
  with batch 6 interpolated) and 1.88x on H100 at batch 16 (0.342 / 0.182, where 0.182 s is batch 8 on one
  H100 with the setting on).

### 5.1 Finding the cause (L40S, batch 12)

**Step 1: is the link between the cards too slow? No.** Copying one tensor the size of the model's weights
(455 MB) took 20.1 ms in each direction, **22.63 GB/s**, and arrived intact (measured on `easley056`).
Sending weights out and gradients back would be about 40 ms, about 4% of the extra time. Limits: one large
tensor, not the many small ones `DataParallel` moves; not measured on H100.

**Step 2: which part of the step is slow?** [scripts/phase0_profile.py](../scripts/phase0_profile.py) uses
`DataParallel` and times each phase. Times in ms, setting on:

| Phase | 1 GPU | 2 GPUs |
|---|---:|---:|
| forward + loss | 242.8 | **1,415.9** |
| backward | 502.5 | 276.3 (1.82x faster) |
| optimizer step | 14.8 | 14.8 |
| EMA update | 10.3 | 10.3 |
| data wait, copy to GPU, noise | 1.5 | 1.5 |
| **sum** | 771.9 | 1,718.8 |
| new GPU memory requests on GPU 0 (whole pass) | 686 | **17,126** |

The whole slowdown is in the forward phase; the backward pass, including combining gradients, got faster. The
profiler was written for 1 GPU and its timing points wait only for GPU 0; both phases end with results arriving
there.

**Step 3: turn `cudnn.benchmark` off.** Only that line changed:

| | 1 GPU, on | 1 GPU, off | 2 GPUs, on | 2 GPUs, off |
|---|---:|---:|---:|---:|
| step (s) | 0.761 | 0.783 | 1.716 | **0.502** |
| forward + loss (ms) | 242.8 | 243.7 | 1,415.9 | **198.9** |
| backward (ms) | 502.5 | 523.9 | 276.3 | 285.2 |
| new memory requests | 686 | 375 | 17,126 | **353** |

**Step 4: confirm in the real training loop:** 0.781 s on 1 GPU and 0.501 s on 2 (section 5), within 2 ms of the
profiler.

**What is shown and what is not.** The setting causes most of the slowdown. **How** it does so is an inference:
the likely explanation is that under `DataParallel` the library repeats its method trials on every step
(**unverified**). With the setting off, the backward pass is 1.84x faster than on 1 GPU but the forward pass only
1.23x; it takes about 77 ms more than half the 1-GPU time (computed). Copying the model to the second card every
step probably accounts for part of that (**unverified**; the weight copy alone is about 20 ms).

## 6. Training with DDP
[slurm/ddp_bench.sh](../slurm/ddp_bench.sh) runs the patched code ([patches 0001 and 0002](../patches/)) under
`torchrun`, one process per GPU. It keeps section 5's total batch, 300 steps and median after step 30. Each
job trains twice on one node, with `cudnn.benchmark` on and then off. All four runs finished with `status=OK`
and 300 steps logged (measured).

| Card, total batch | `cudnn.benchmark` | s/step | Images/s | Typical memory per GPU (MiB) | Peak memory per GPU (MiB) | Median utilization |
|---|---|---|---|---|---|---|
| L40S, 12 | on | **0.405** | 29.6 | 22,547 / 22,413 | 22,547 / 22,413 | 99% / 100% |
| L40S, 12 | off | 0.416 | 28.8 | 20,433 / 20,433 | 20,433 / 20,433 | 99% / 100% |
| H100, 16 | on | **0.191** | 83.8 | 29,841 / 29,841 | 45,719 / 45,719 | 98% / 99% |
| H100, 16 | off | 0.196 | 81.6 | 28,639 / 28,641 | 28,639 / 28,641 | 98% / 99% |

**How many times faster DDP on 2 GPUs is** (computed from the step times):

| Compared with | L40S | H100 |
|---|---|---|
| 1 GPU, setting on (0.762 / 0.342 s), DDP on | **1.88x** (efficiency 0.94) | **1.79x** (efficiency 0.90) |
| 1 GPU, setting off (0.781 / 0.345 s), DDP off | 1.88x | 1.76x |
| `DataParallel` on 2 GPUs, setting off (0.501 / 0.268 s), DDP on | 1.24x | 1.40x |
| `DataParallel` on 2 GPUs, as shipped (1.704 / 1.059 s), DDP on | 4.21x | 5.54x |

- **The setting no longer needs changing.** With DDP, turning it off was about 3% slower on both cards
  (computed; one run each).
- **Close to the ceilings** of section 5: 1.79x against 1.88x on H100, 1.88x against about 2.0x on L40S.
- **Both GPUs were busy**, 98% to 100%. The H100 `DataParallel` run with the setting off showed 62% / 44%.
- **Startup memory spike:** on H100 with the setting on, the peak was 45,719 MiB against a typical 29,841; with
  it off there was none. The likely cause is the convolution method trials (**unverified**). An L40S run in the
  [tutorial](ddp_tutorial.md)'s section 8 had one reading of 43,091 MiB as training restarted. Memory is
  sampled every 0.5 s here, so a shorter spike can be missed.
- **Not identical set-ups:** each DDP process has its own 8 data workers (16 in total, against 8), and the
  1-GPU and `DataParallel` figures come from earlier jobs.

### 6.1 Image quality against the 1-GPU baseline
[slurm/ddp_train.sh](../slurm/ddp_train.sh) trained with DDP on 2 H100 to 100,000 steps with the baseline's
total batch (16), learning rate (2e-5), time steps and `cudnn.benchmark` setting. Scores are on the 355-image
test subset (measured).

| Step | 1 GPU baseline (PSNR / SSIM) | DDP, 2 H100 (PSNR / SSIM) | PSNR difference |
|---|---|---|---|
| 25,000 | 21.30 / 0.505 | 20.22 / 0.483 | -1.08 dB |
| 50,000 | 24.22 / 0.607 | 22.98 / 0.577 | -1.24 dB |
| 75,000 | 28.39 / 0.719 | 27.89 / 0.709 | -0.50 dB |
| 100,000 | 32.49 / 0.814 | 32.02 / 0.804 | -0.46 dB |

**Training time,** added up from the time stamps in each run's `stdout.txt` (measured). It covers training
steps and checkpoint saves, and leaves out job start-up, queue waits, restarts and scoring.

| Step | 1 GPU: time | 1 GPU: PSNR | DDP, 2 H100: time | DDP: PSNR |
|---|---|---|---|---|
| 25,000 | 2.40 h | 21.30 | 1.34 h | 20.22 |
| 50,000 | 4.80 h | 24.22 | 2.68 h | 22.98 |
| 75,000 | 7.20 h | 28.39 | 4.03 h | 27.89 |
| 100,000 | 9.59 h | 32.49 | 5.37 h | 32.02 |

- **DDP follows the baseline's curve, a little behind at all four points.** The gap went from about 1.2 dB at
  50,000 steps to about 0.5 dB at 75,000 and 100,000.
- **In steps,** 0.46 dB is about 3,000 steps of the baseline's progress at that stage (computed).
- **In time,** 100,000 steps took 5.37 h with DDP and 9.59 h on 1 GPU, 1.79x faster (0.193 against 0.345 s per
  step). DDP held 2 cards, so it used 10.7 GPU-hours against 9.6. After 5.37 h, the 1-GPU run would be near
  step 56,000, about 25 dB (interpolated).
- **Not shown:** that the two are equal, or that DDP is worse. There is one run of each, the four points come
  from the same run, and run-to-run variation has not been measured.

## 7. What we got wrong along the way

| Expectation | What happened |
|---|---|
| `DataParallel` would fall short of the ceiling but still beat 1 GPU | As shipped it was 2.2x (L40S) and 3.1x (H100) slower |
| GPU traffic was the likely cause of the slowdown | The L40S link copied at 22.63 GB/s; the H100 have NVLink |
| GPU 0 would use more memory than GPU 1 | True on L40S, false on H100 |
| A DDP gradient exchange of about 10 ms, assuming 50 GB/s | The measured L40S copy speed gives about 20 ms; DDP's own library (NCCL) is not measured |
| Inference whole jobs of about 140, 100 and 85 s, from a fixed 60 s overhead | 108, 53 and 38 s: the overhead is not fixed |

Two that held: inference sampling was estimated at 78, 39 and 26 s and measured 76.9, 38.8 and 25.8 s, and the
DDP step on 2 L40S was projected at about 0.42 s and measured 0.405 s.

## 8. Reproduce
Run in `~/ECE_551_problems_ML/slurm` unless a command says otherwise. Set variables in the shell, not with
`--export` (it holds jobs on the H100 partition). `main` returns exit code 0 even after a crash, so check the
result line, not only the job state.

**Inference** (1 GPU first; the others compare against it):

```bash
JID1=$(sbatch --parsable --gres=gpu:l40s:1 infer_multi_gpu.sh); echo $JID1
REF=pinfer_L40S_1gpu_s10_$JID1 sbatch --dependency=afterok:$JID1 infer_multi_gpu.sh
REF=pinfer_L40S_1gpu_s10_$JID1 sbatch --dependency=afterok:$JID1 --gres=gpu:l40s:3 infer_multi_gpu.sh
```

**Training, as shipped:**

```bash
BATCH=12 sbatch --partition=l40s --gres=gpu:l40s:1 scaling_bench.sh
BATCH=12 sbatch --partition=l40s --gres=gpu:l40s:2 scaling_bench.sh
sbatch --gres=gpu:h100:1 scaling_bench.sh
sbatch --gres=gpu:h100:2 scaling_bench.sh
```

**Training with the setting off.** These make temporary copies on the cluster; the `_nobench` tag keeps the
earlier results from being overwritten. Check that each `grep` shows the change before submitting.

```bash
cd ~/ECE_551_problems_ML/fast-ddpm && sed 's/cudnn.benchmark = True/cudnn.benchmark = False/' fast_ddpm_main.py > fast_ddpm_main_nobench.py && grep -n "cudnn.benchmark" fast_ddpm_main_nobench.py
cd ~/ECE_551_problems_ML/slurm && sed -e 's/python fast_ddpm_main.py/python fast_ddpm_main_nobench.py/' -e 's/^TAG=.*/&_nobench/' scaling_bench.sh > scaling_bench_nobench.sh && grep -n -E "^TAG=|python fast_ddpm" scaling_bench_nobench.sh
```

Then use `scaling_bench_nobench.sh` in place of `scaling_bench.sh` in the four commands above.

**Training with DDP** (first make the patched copy: [ddp_tutorial.md](ddp_tutorial.md), section 6.3):

```bash
sbatch ddp_bench.sh
sbatch --partition=l40s --gres=gpu:l40s:2 ddp_bench.sh
grep -h RESULT ddp-bench-*.out
```

**Phase profile** (run the second after the first: they write the same file names; read the per-job `.out` files):

```bash
P1=$(BATCH=12 sbatch --parsable --partition=l40s --gres=gpu:l40s:1 phase0_profile.sh); echo $P1
BATCH=12 sbatch --dependency=afterany:$P1 --partition=l40s --gres=gpu:l40s:2 phase0_profile.sh
```

For the setting-off profile, copy the profiler and run the copy from the `fast-ddpm` folder, once on 1 GPU and
once on 2:

```bash
sed 's/cudnn.benchmark = True/cudnn.benchmark = False/' ~/ECE_551_problems_ML/scripts/phase0_profile.py > ~/profile_nobench.py
sbatch --partition=l40s --gres=gpu:l40s:2 --cpus-per-task=8 --mem=32G --time=00:20:00 --output=$HOME/nobench-2gpu-%j.out --wrap='source ~/.bashrc; conda activate fastddpm; cd ~/ECE_551_problems_ML/fast-ddpm; python ~/profile_nobench.py --batch 12'
```

**GPU-to-GPU copy test.** Save as `~/gpucopy.py`:

```python
import time, torch
n = 113_669_761                      # one fp32 copy of the model's weights, about 455 MB
a = torch.randn(n, device="cuda:0")
for src, dst in (("cuda:0", "cuda:1"), ("cuda:1", "cuda:0")):
    x = a.to(src)
    y = x.to(dst)                    # warm-up
    torch.cuda.synchronize(src); torch.cuda.synchronize(dst)
    t = time.perf_counter()
    for _ in range(10):
        y = x.to(dst)
    torch.cuda.synchronize(src); torch.cuda.synchronize(dst)
    dt = (time.perf_counter() - t) / 10
    print(f"{src} -> {dst}: {dt * 1000:.1f} ms per copy = {n * 4 / dt / 1e9:.2f} GB/s | data intact: {torch.equal(x.cpu(), y.cpu())}")
```

```bash
sbatch --partition=l40s --gres=gpu:l40s:2 --time=00:05:00 --output=$HOME/gpucopy-%j.out --wrap='source ~/.bashrc; conda activate fastddpm; hostname; python ~/gpucopy.py'
```

## 9. Job record

| Measurement | Slurm jobs |
|---|---|
| Inference 1, 2, 3 L40S (and the 32-image test) | 1469041, 1469042, 1469043 (1469021) |
| Training H100, setting on, 1 and 2 GPUs | 1449615, 1450309 |
| Training L40S, setting on, 1 GPU (the 2-GPU job followed it) | 1450314, 1450315 |
| Training L40S, setting off, 1 and 2 GPUs | 1469107, 1469108 |
| Training H100, setting off, 1 and 2 GPUs | 1469115, 1469116 |
| Copy test | 1469058 |
| Phase profile, setting on, 1 and 2 GPUs | 1469060, 1469061 |
| Phase profile, setting off, 1 and 2 GPUs | 1469083, 1469082 |
| DDP training and resume check, 2 L40S | 1514491 |
| Score of that checkpoint on 1 GPU | 1514492 |
| DDP timing, H100 and L40S (setting on and off in each) | 1514515 (`easley054`), 1514516 (`easley057`) |
| DDP long training, 2 H100: to 25,000 steps, then to 100,000 | 1514537, 1514678 (`easley054`) |
| Scores of those checkpoints | 1514538, 1514679 |

## 10. Limits and what is next
- **One run per setting.** Repeat the key runs before quoting small differences.
- **One run of each for quality.** DDP and 1 GPU were compared up to 100,000 steps (section 6.1). A multi-GPU
  run still has to reach the finished baseline (37.457 dB / 0.9155 at 500,000 steps).
- **One node.** Multi-node is untested.
- **Cause only profiled on L40S.** On H100, the training loop shows the same fix working, but its phases were
  not timed.
- **Optional:** 3 L40S training with the setting off, for a 1, 2, 3 curve next to inference.
- **Next:** repeat a run with another seed to measure run-to-run variation.
