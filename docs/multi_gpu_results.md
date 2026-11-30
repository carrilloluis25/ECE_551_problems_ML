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

DDP training is **not built yet**.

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

## 6. What we got wrong along the way

| Expectation | What happened |
|---|---|
| `DataParallel` would fall short of the ceiling but still beat 1 GPU | As shipped it was 2.2x (L40S) and 3.1x (H100) slower |
| GPU traffic was the likely cause of the slowdown | The L40S link copied at 22.63 GB/s; the H100 have NVLink |
| GPU 0 would use more memory than GPU 1 | True on L40S, false on H100 |
| A DDP gradient exchange of about 10 ms, assuming 50 GB/s | The measured L40S copy speed gives about 20 ms; DDP's own library (NCCL) is not measured |
| Inference whole jobs of about 140, 100 and 85 s, from a fixed 60 s overhead | 108, 53 and 38 s: the overhead is not fixed |

The one that held: inference sampling was estimated at 78, 39 and 26 s and measured 76.9, 38.8 and 25.8 s.

## 7. Reproduce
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

## 8. Job record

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

## 9. Limits and what is next
- **One run per setting.** Repeat the key runs before quoting small differences.
- **Speed only for training.** No loss curve or image score has been compared across 1 and 2 GPUs, or with the
  setting off. A multi-GPU training run still has to match the single-GPU baseline (37.457 dB / 0.9155).
- **One node.** Multi-node is untested.
- **Cause only profiled on L40S.** On H100, the training loop shows the same fix working, but its phases were
  not timed.
- **Optional:** 3 L40S training with the setting off, for a 1, 2, 3 curve next to inference.
- **Next:** DDP. It uses one process per GPU and does not copy the model on every step. It has to beat
  **0.501 s/step** on 2 L40S (batch 12) and **0.268 s/step** on 2 H100 (batch 16). For L40S, a rough projection from the phase times (forward halved, backward as measured here) is about
  0.42 s (**unverified**).
