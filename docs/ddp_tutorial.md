# DDP tutorial: from two GPUs to DDP training code

A first start on multi-GPU computing on Easley:
- **Step 1:** two GPUs, one process each, that exchange data.
- **How to check** that a job really used 2 GPUs and not 1.
- **Step 2:** check that DDP on 2 GPUs computes the same gradient as one batch without DDP.
- **Step 3:** see how the training images are split between the GPUs.
- **Step 4:** add DDP to Fast-DDPM's training code (a patch), then check it on GPUs.
- **Step 5:** time it.
- **Step 6:** train for real and compare with the 1-GPU baseline.

**Where it stands:** steps 1 to 6 have run on Easley. On 2 GPUs, DDP trains 1.88x (L40S) and 1.79x (H100)
faster than on 1. After 100,000 steps on 2 H100 the DDP model scored 32.02 dB against the 1-GPU baseline's
32.49 dB, with one run of each (section 10.1). Background on `torchrun`,
`DataParallel` and DDP is in [multi_gpu_background.md](multi_gpu_background.md).

## 0. Where your job runs: partition, node, GPU

| Word | What it is | Example |
|---|---|---|
| **Cluster** | all the computers managed together | Easley |
| **Partition** | a **named group of nodes** that you submit jobs to, with its own limits | `l40s` |
| **Node** | **one computer** in a partition | `easley056` |
| **GPU** | a card inside a node; an `l40s` node has 4 | 2 of the 4 |

**`easley056` is a node, not a partition.** `l40s` is the partition, and it holds the nodes `easley055`,
`easley056` and `easley057`.

```text
Easley (cluster)
└── partition l40s
    ├── node easley055: 4 L40S
    ├── node easley056: 4 L40S   <- if your job shows this name, Slurm put it on this computer
    └── node easley057: 4 L40S
```

- **You choose the partition** (`--partition=l40s`) and how many GPUs (`--gres=gpu:l40s:2`).
- **Slurm chooses the node.** It can differ from job to job: in this project's training runs, the 1-GPU job
  1469107 ran on `easley056` and the 2-GPU job 1469108 on `easley057`.
- **You get only what you asked for.** Asking for 2 GPUs gives you 2 of that node's 4. Other jobs may use the
  rest at the same time.
- Two ranks showing the same node name means both processes ran on **one computer**.

To see the partition's nodes and what is in them:

```bash
sinfo -p l40s -o "%P %a %l %D %G %N"
```

The columns are partition, up or down, time limit, number of nodes, GPUs per node and node names. The
`interactive` and `debug` partitions use these same three nodes, and `scavenger` includes them with more nodes,
so one computer can belong to several partitions.

## 1. What you need, and where the files must be
- The repo cloned in your Easley home folder, as `~/ECE_551_problems_ML`.
- The `fastddpm` conda environment ([hpc_tutorial.md](hpc_tutorial.md)).

| File | Path on Easley |
|---|---|
| Step 1 script, [scripts/hello_ddp.py](../scripts/hello_ddp.py) | `~/ECE_551_problems_ML/scripts/hello_ddp.py` |
| GPU check, [scripts/verify_gpus.py](../scripts/verify_gpus.py) | `~/ECE_551_problems_ML/scripts/verify_gpus.py` |
| GPU check job, [slurm/verify_gpus.sh](../slurm/verify_gpus.sh) | `~/ECE_551_problems_ML/slurm/verify_gpus.sh` |
| Step 2 script, [scripts/toy_grad_check.py](../scripts/toy_grad_check.py) | `~/ECE_551_problems_ML/scripts/toy_grad_check.py` |
| Step 3 script, [scripts/sampler_check.py](../scripts/sampler_check.py) | `~/ECE_551_problems_ML/scripts/sampler_check.py` |
| Step 4 patches, [0001](../patches/0001-training-controls.patch) and [0002](../patches/0002-ddp-training.patch) | `~/ECE_551_problems_ML/patches/` |
| GPU check 1, [script](../scripts/ddp_grad_check_fastddpm.py) and [job](../slurm/ddp_grad_check.sh) | `~/ECE_551_problems_ML/scripts/` and `slurm/` |
| GPU checks 2 and 3, [job](../slurm/ddp_train_check.sh) and [checker](../scripts/check_ddp_checkpoint.py) | `~/ECE_551_problems_ML/slurm/` and `scripts/` |
| Step 5, [slurm/ddp_bench.sh](../slurm/ddp_bench.sh) | `~/ECE_551_problems_ML/slurm/ddp_bench.sh` |
| Step 6, [job](../slurm/ddp_train.sh) and [loss comparison](../scripts/compare_loss.py) | `~/ECE_551_problems_ML/slurm/` and `scripts/` |
| The patched copy of Fast-DDPM (you make it in section 6.3) | `~/fast-ddpm-ddp` |

The commands for steps 1 and 2 use full paths, so you can submit them from any folder. If you keep a script
somewhere else, change the path in the command. Their output files go to your home folder.

```bash
cd ~/ECE_551_problems_ML && git pull
```

## 2. Step 1: two GPUs that talk to each other

**Check the syntax** on the login node (seconds, no GPU; it does not catch errors that appear only while
running):

```bash
conda activate fastddpm && python -m py_compile ~/ECE_551_problems_ML/scripts/hello_ddp.py && echo "syntax OK"
```

**Submit:**

```bash
sbatch --partition=l40s --gres=gpu:l40s:2 --time=00:05:00 --output=$HOME/hello_ddp-%j.out --wrap='source ~/.bashrc; conda activate fastddpm; torchrun --standalone --nproc_per_node=2 ~/ECE_551_problems_ML/scripts/hello_ddp.py'
```

When the job has left `squeue --me`:

```bash
cat "$(ls -t ~/hello_ddp-*.out | head -1)"
```

| Part of the command | What it does |
|---|---|
| `--partition=l40s` | choose a node from the `l40s` group |
| `--gres=gpu:l40s:2` | **allocates 2 L40S** on that node |
| `--time=00:05:00` | 5 minute limit |
| `--output=...` | output file; `%j` is the job ID. With no `--error`, errors go there too |
| `--wrap='...'` | the commands the job runs, so no separate job script is needed |
| `torchrun --standalone` | start the processes on this one node |
| `--nproc_per_node=2` | **start 2 processes** |

**Expected output** (from the 2-L40S run; `torchrun` warning lines left out):

```text
rank 0/2 local_rank 0 host easley056 gpu cuda:0
rank 1/2 local_rank 1 host easley056 gpu cuda:1
rank 1: got 3.0, expected 3.0
rank 0: got 3.0, expected 3.0
```

Your node name may differ, and the lines may come in another order or run together, because the processes
print independently. A warning that `torchrun` set `OMP_NUM_THREADS` to 1 is normal here.

| Line in the script | What it does |
|---|---|
| `dist.init_process_group(backend="nccl")` | connects the processes; NCCL moves data between NVIDIA GPUs |
| `dist.get_rank()`, `dist.get_world_size()` | this process's number, and how many there are |
| `int(os.environ["LOCAL_RANK"])` | its number on this node, used to pick a GPU |
| `torch.cuda.set_device(local_rank)` | from here on, `cuda` means this process's GPU |
| `dist.all_reduce(x, op=dist.ReduceOp.SUM)` | adds `x` over all ranks; every rank gets the total |
| `dist.destroy_process_group()` | shuts the group down |

With N processes every rank should get N(N+1)/2.

## 3. How to check you are on 2 GPUs and not 1
Asking for 2 GPUs and using 2 GPUs are separate things, so check each link:

| Question | Where to look | 1 GPU | 2 GPUs |
|---|---|---|---|
| What did I **ask** for? | `--gres` | `gpu:l40s:1` | `gpu:l40s:2` |
| What did Slurm **give**? | `sacct ... AllocTRES` | `gres/gpu:l40s=1` | `gres/gpu:l40s=2` |
| What can the job **see**? | `nvidia-smi -L` inside the job | 1 line | 2 lines with **different UUIDs** |
| What is each process **using**? | the driver's process list | 1 process, 1 UUID | 2 processes, **2 different UUIDs** |

A UUID is a GPU's unique ID. `cuda:0` and `cuda:1` are only numbers **inside your job**, and
`CUDA_VISIBLE_DEVICES` is a list of numbers too, so use UUIDs to tell physical cards apart.

**`rank 0/2` alone does not prove 2 GPUs.** `torchrun` starts as many processes as `--nproc_per_node` says; it
does not take that number from `--gres`. Keep the two equal.

### 3.1 Run the check, once with 2 GPUs and once with 1
[slurm/verify_gpus.sh](../slurm/verify_gpus.sh) prints all of the in-job evidence. It starts one process per GPU
it can see.

```bash
cd ~/ECE_551_problems_ML/slurm && sbatch verify_gpus.sh
```

```bash
cd ~/ECE_551_problems_ML/slurm && sbatch --gres=gpu:l40s:1 verify_gpus.sh
```

When both have finished, in the same folder:

```bash
head -50 verify-gpus-*.out
```

| Look for | 2-GPU job | 1-GPU job |
|---|---|---|
| Section 1, partition and node | `l40s`, one of its nodes | the same partition, maybe another node |
| Section 2, `nvidia-smi -L` | `GPU 0` and `GPU 1`, different UUIDs | only `GPU 0` |
| Section 3, one line per rank | 2 lines ending in different UUIDs, matching section 2 | 1 line |
| Last line | `VERDICT: 2 process(es) on 2 different GPU(s), 1 node` | `VERDICT: 1 process(es) on 1 different GPU(s), 1 node` |

`VERDICT: SHARING` means several processes are on one card. `VERDICT: UNCLEAR` means the check could not match
a process to exactly one card; it prints the driver's list so you can look.

**Real output, 2 GPUs** (job 1470694; `torchrun` warning lines left out):

```text
== 1. what Slurm gave job 1470694 ==
partition I asked for     : l40s
nodes in that partition   : easley[055-057]
node(s) Slurm gave my job : easley056  (count: 1)
this script is running on : easley056
CUDA_VISIBLE_DEVICES      : 0,1
== 2. GPUs this job can see ==
GPU 0: NVIDIA L40S (UUID: GPU-b620f9a4-cd68-a19f-1bbc-8fa15fc9b247)
GPU 1: NVIDIA L40S (UUID: GPU-00da631b-b8c1-825f-f877-abe0af77af13)
== 3. which GPU each process uses (2 process(es) started) ==
rank 0 local_rank 0 node easley056 pid 1606248 -> GPU-b620f9a4-cd68-a19f-1bbc-8fa15fc9b247
rank 1 local_rank 1 node easley056 pid 1606249 -> GPU-00da631b-b8c1-825f-f877-abe0af77af13
VERDICT: 2 process(es) on 2 different GPU(s), 1 node
```

**Real output, 1 GPU** (job 1470695):

```text
== 1. what Slurm gave job 1470695 ==
partition I asked for     : l40s
nodes in that partition   : easley[055-057]
node(s) Slurm gave my job : easley056  (count: 1)
this script is running on : easley056
CUDA_VISIBLE_DEVICES      : 0
== 2. GPUs this job can see ==
GPU 0: NVIDIA L40S (UUID: GPU-b620f9a4-cd68-a19f-1bbc-8fa15fc9b247)
== 3. which GPU each process uses (1 process(es) started) ==
rank 0 local_rank 0 node easley056 pid 1606711 -> GPU-b620f9a4-cd68-a19f-1bbc-8fa15fc9b247
VERDICT: 1 process(es) on 1 different GPU(s), 1 node
```

**How to read the pair:**
- Both ran on the same node, so **the node name says nothing about the number of GPUs**.
- The 2-GPU job has two UUIDs, and each rank is on a different one. The 1-GPU job has one.
- The 1-GPU job got the card `b620f9a4`, which the 2-GPU job also had. A node's cards are handed out again to
  later jobs.

### 3.2 What Slurm gave the job
After a job ends, put its ID in place of `JOBID`:

```bash
sacct -j JOBID -X --format=JobID,Partition,NNodes,NodeList,AllocTRES%70,State
```

`Partition` is the group, `NodeList` is the computer, and `AllocTRES` includes the GPU count.

### 3.3 Real examples from this project
**What a 2-GPU job could see** (inference job 1469021, `infer_multi_gpu.sh`; shortened):

```text
nodes: 1  (easley055)   this node: easley055
GPUs this job can see: 2   CUDA_VISIBLE_DEVICES=0,1   CPUs: 16
GPU 0: NVIDIA L40S (UUID: GPU-aa26745e-2c41-9daa-4674-51f7b874c88b)
GPU 1: NVIDIA L40S (UUID: GPU-ef388a36-cfbd-7988-4235-346d3f54c63b)
[rank 0/2] host=easley055 local_rank=0 device=cuda:0 gpu=NVIDIA L40S job=1469021
[rank 1/2] host=easley055 local_rank=1 device=cuda:1 gpu=NVIDIA L40S job=1469021
```

**1 against 2 GPUs in the training benchmark** (`DataParallel`, L40S, batch 12, `cudnn.benchmark` off):

| Job | Allocated | Node | Peak memory per GPU (MiB) |
|---|---|---|---|
| 1469107 | `gres/gpu:l40s=1` | `easley056` | GPU 0: 39,569 |
| 1469108 | `gres/gpu:l40s=2` | `easley057` | GPU 0: 19,947, GPU 1: 19,401 |

In the 2-GPU job, both cards held a large amount of memory, about half of the 1-GPU figure each, which shows
the work was on both.

**While a job is running**, memory and utilization on each card are another sign. The benchmark scripts record
them with `nvidia-smi`.

## 4. Step 2: is the gradient the same?
DDP gives each rank part of the batch and averages the ranks' gradients. This step checks that the result
equals the gradient from the whole batch, using [scripts/toy_grad_check.py](../scripts/toy_grad_check.py).

**What the script does:**
1. Every rank builds the same 8 random images and the same small model (the shared seed is deliberate).
2. It computes the **reference** gradient from all 8 images without DDP.
3. Each rank takes its share and runs it through the model **wrapped in DDP**; `backward()` averages the
   gradients over the ranks.
4. It compares the two, and prints `PASS` if the largest relative difference is below `1e-9`.

| Key line | Why |
|---|---|
| `start = sum(sizes[:rank])` | this rank's share begins after the shares of earlier ranks |
| `images[start:start + sizes[rank]]`, same for `noise` | take the share; each image keeps its own noise |
| `DDP(model, device_ids=[local_rank])` | `local_rank`, because GPU numbers start at 0 on each node |
| `loss_fn(ddp_model(my_images), my_noise).backward()` | go through `ddp_model`, so gradients are averaged |

For each parameter tensor, "relative difference" is the largest absolute gradient error divided by the largest
absolute reference gradient value. The script reports the worst tensor.

### 4.1 Run it
Predict `PASS` or `FAIL` for each split first. One job runs both: `4,4` (4 images per rank), then `6,2`.

```bash
sbatch --partition=l40s --gres=gpu:l40s:2 --time=00:05:00 --output=$HOME/grad_check-%j.out --wrap='source ~/.bashrc; conda activate fastddpm; torchrun --standalone --nproc_per_node=2 ~/ECE_551_problems_ML/scripts/toy_grad_check.py 4,4; torchrun --standalone --nproc_per_node=2 ~/ECE_551_problems_ML/scripts/toy_grad_check.py 6,2'
```

```bash
cat "$(ls -t ~/grad_check-*.out | head -1)"
```

### 4.2 Expected output
Result lines from job 1470665 on `easley056`:

```text
rank 0: images 0 to 3 | largest relative gradient difference 2.3e-16 | PASS
rank 1: images 4 to 7 | largest relative gradient difference 2.5e-16 | PASS
rank 1: images 6 to 7 | largest relative gradient difference 4.1e-01 | FAIL
rank 0: images 0 to 5 | largest relative gradient difference 4.1e-01 | FAIL
```

The tiny numbers in the first two lines are rounding and may differ slightly.

### 4.3 Why `6,2` is supposed to fail
Let `L0` and `L1` be each rank's loss, averaged over its own images.

| | Weights |
|---|---|
| Whole batch of 8 with a 6 and 2 split | (6/8)·L0 + (2/8)·L1 |
| DDP's equal average | (1/2)·L0 + (1/2)·L1 |

DDP gives each rank an equal vote, so each of the 2 images counts 3 times as much as one of the 6. With 4 and 4,
each image gets 1/2 × 1/4 = 1/8, the same as in the whole batch. This `FAIL` also shows that the check can
detect a wrong gradient.

### 4.4 What this means for Fast-DDPM

| The match relies on | Fast-DDPM |
|---|---|
| A loss averaged over images | yes: `sg_noise_estimation_loss` sums over each image's pixels, then averages over the batch (upstream code) |
| Normalization within each image | yes: GroupNorm |
| No random dropout | yes: `dropout: 0.0` in `ldfd_linear.yml` |
| Equal image counts per rank | yes: `DistributedSampler` (step 3) |

## 5. Step 3: who gets which images?
With DDP every process has its **own data loader**. `DistributedSampler` gives each rank its own share of the
data. This step looks only at image numbers, so it **runs on the login node: no GPU, no Slurm job**.

```bash
conda activate fastddpm && python ~/ECE_551_problems_ML/scripts/sampler_check.py
```

**Output on Easley:**

```text
drop_last=False: rank 0 gets 6606, rank 1 gets 6606 | images used twice: 1 | images left out: 0
   image 3002: in rank 0: True, in rank 1: True
drop_last=True: rank 0 gets 6605, rank 1 gets 6605 | images used twice: 0 | images left out: 1
WITHOUT set_epoch: epoch 2 has the same order as epoch 1: True
WITH set_epoch   : epoch 2 has the same order as epoch 1: False
WITH set_epoch   : rank 0 images it had in both epochs: 3300 of 6606
```

**What it shows**, for 13,211 images on 2 ranks:
- **Each epoch is the whole dataset**, split between the ranks. It is not divided across epochs.
- 13,211 is odd. By default (`drop_last=False`) one image is **repeated in the same epoch** so both ranks get
  6,606. With `drop_last=True` each gets 6,605 and one image is skipped that epoch. Either way the counts are
  **equal**, which step 2 showed is needed.
- **Without `set_epoch`**, every epoch has the same order and each rank keeps the same images.
- **With `set_epoch(epoch)`**, the order and each rank's share change. Some images stay with a rank by chance.

With the default, 2 L40S at total batch 12 means 6 images per GPU and 1,101 steps per epoch. 2 H100 at total
batch 16 means 8 per GPU and 826 steps, with a last batch of 6 on **both** GPUs (computed).

**The sampler's seed must be the same on every rank.** The ranks then shuffle the same way and take different
positions. A comparison on a Mac with the same sampler:

| Sampler seeds of rank 0 and rank 1 | Images on both ranks | Images on neither rank |
|---|---|---|
| same: 1000, 1000 | 1 (the expected repeat) | 0 |
| different: 1000, 1001 | 3,341 | 3,340 |

With different seeds, about a quarter of the images would be skipped in that epoch, with no error.

## 6. Step 4: DDP in Fast-DDPM's training code
[patches/0002-ddp-training.patch](../patches/0002-ddp-training.patch) goes **on top of patch 0001**. One code
base then works both ways:
- **plain `python`:** `DataParallel`, as before;
- **`torchrun`:** DDP, one process per GPU. Only LDFDCT and BRATS **training** (`sg_train`) is supported;
  sampling, testing and PMUB stop with an error.

### 6.1 Words used in the code

| Name | Meaning |
|---|---|
| `distributed` | `True` when DDP has been started |
| `rank` | this process's number in the whole job |
| `local_rank` | its number on its node; picks the GPU |
| `world` | how many processes there are (1 with plain `python`) |
| `total_batch` | the batch size in the config: the **total** per training step |
| `sampler` | gives this rank its share of the images (`None` with plain `python`) |
| `args.seed` | the base seed; **same** on every rank, used by the sampler |
| `seed` | `args.seed + rank`; **different** on every rank, used for noise and time steps |
| `is_main` | `True` with plain `python` or on rank 0; the process in charge of files and logs |
| `self.device` | where this process's tensors go (its current GPU) |

### 6.2 What the patch changes

**Training loop** (`runners/diffusion.py`):

```python
sampler = DistributedSampler(dataset, shuffle=True, seed=args.seed) if distributed else None
train_loader = data.DataLoader(dataset, batch_size=total_batch // world,   # images per PROCESS
                               shuffle=(sampler is None), sampler=sampler, ...)
model = DDP(model, device_ids=[local_rank])        # with plain python: DataParallel, as before
...
sampler.set_epoch(epoch)                           # at the start of every epoch, with DDP
```

**Saving and resuming:** only `is_main` saves. The EMA helper (`models/ema.py`) now looks inside DDP as well as
`DataParallel`, so its saved names stay the same. On resume, the checkpoint loads into main memory
(`map_location="cpu"`), so the ranks do not all load onto GPU 0, and the EMA tensors are then moved to
`self.device`.

**Startup and errors** (`fast_ddpm_main.py`):

| Change | Why |
|---|---|
| when `torchrun` set `LOCAL_RANK`: `torch.cuda.set_device(local_rank)`, then `init_process_group("nccl")` | each process needs its own GPU, **before** anything uses the GPU or touches folders |
| `seed = args.seed + rank` for the torch, NumPy and CUDA seeds | with one seed, every rank would draw the same noise and time steps |
| only `is_main` makes or deletes run folders and writes `config.yml`, `stdout.txt` and TensorBoard; the others wait at `dist.barrier()` | processes must not delete or write over the same files |
| after an error, `main` returns 1; DDP is shut down only after success | before, a crash returned 0, so `torchrun` could take it for success and leave other ranks waiting |

With 2 ranks, the loss in `stdout.txt` is the loss on **rank 0's share** of the batch only. DDP still averages
both ranks' gradients. Random draws also differ from a 1-GPU run, so the two will not log the same numbers.

### 6.3 Make a separate patched copy on Easley
Keep `~/ECE_551_problems_ML/fast-ddpm` as it is: the other job scripts use it.

```bash
cd ~/ECE_551_problems_ML && git pull
```

```bash
git clone git@github.com:carrilloluis25/Fast-DDPM.git ~/fast-ddpm-ddp && cd ~/fast-ddpm-ddp && git checkout 1bff043
```

A `detached HEAD` message is normal. Apply both patches, in this order:

```bash
cd ~/fast-ddpm-ddp && git apply ~/ECE_551_problems_ML/patches/0001-training-controls.patch && git apply ~/ECE_551_problems_ML/patches/0002-ddp-training.patch && echo "both patches applied"
```

Check the patched files:

```bash
cd ~/fast-ddpm-ddp && git hash-object fast_ddpm_main.py runners/diffusion.py models/ema.py | cut -c1-7
```

Expected (and seen on Easley):

```text
f5b9417
8c59ee6
da5d95d
```

A fresh clone has no `ldfd_smoke_test.yml` or `ldfd_train_smoke.yml`. If you already made them in the original
folder, copy them:

```bash
cp ~/ECE_551_problems_ML/fast-ddpm/configs/ldfd_smoke_test.yml ~/ECE_551_problems_ML/fast-ddpm/configs/ldfd_train_smoke.yml ~/fast-ddpm-ddp/configs/
```

### 6.4 Careful: a fresh run can delete an old one
In this code, `--ni` works **opposite to its help text**:

| Command | A fresh start when the `--doc` folder already exists |
|---|---|
| without `--ni`, as the job scripts run | **deletes it and starts over, without asking** |
| with `--ni` | asks first |

The patch keeps this original behaviour. Both code folders can use the same results folder on scratch, so use a
**new `--doc` name** for every fresh run, or `--resume_training` to continue one.

### 6.5 What was tested on CPUs
The real startup and training code ran on a Mac with a **very small model, 12 made-up images**, a CPU
communication method in place of NCCL, stand-ins for some Python packages and a newer PyTorch than Easley's.

| Check | Result |
|---|---|
| 2 DDP processes, total batch 4 | 2 images each; different images and noise; the first 3 steps covered all 12 images once |
| Model copies | matching weight totals at every checked step |
| Files | 1 checkpoint and 1 log; model names start with `module.`, EMA names do not, as before |
| Resume | both ranks restored a matching weight total; resuming also worked between DDP and plain `python`, both ways |
| Plain `python`, before and after patch 0002, same seed, 3 steps | same inputs, final weights and EMA |
| Forced error on rank 1 | reported failure and stopped in 4 s; no test processes left |
| Forced error with plain `python` | exit code 1 |
| Full-size model, one random input, no DDP | every weight tensor got a gradient |

**CPU tests cannot show** that GPUs and NCCL work, or that a resumed checkpoint is moved to each GPU correctly.
The GPU checks in sections 7 and 8 cover that.

## 7. GPU check 1: the real model's gradient
Does DDP on 2 GPUs get the same gradient as 1 GPU, for the **real** Fast-DDPM model? Both get the same weights
(the authors' checkpoint), 8 training images, noise and time steps. Nothing is trained or saved.

```bash
cd ~/ECE_551_problems_ML/slurm && sbatch ddp_grad_check.sh
```

```bash
cd ~/ECE_551_problems_ML/slurm && cat "$(ls -t ddp-grad-*.out | head -1)"
```

The job runs the code in `~/fast-ddpm-ddp`. If it runs out of GPU memory, use
`BATCH=4 sbatch ddp_grad_check.sh`. Each row is compared with **1 GPU doing all 8 images at once**:

| Row | Comparison | What it tells us |
|---|---|---|
| 1 | the same run again | how much a repeat varies |
| 2 | 1 GPU, two halves of 4 | the effect of splitting the calculation, without DDP |
| 3 | DDP, 4 + 4 images | **the setup being checked** |
| 4 | DDP, 6 + 2 images | wrong on purpose: shows the check can spot a wrong weighting |

It runs twice, with training's default precision (TF32 on for convolutions) and with TF32 off. **Pass rule
(chosen for this check):** both ranks have the same total gradient size; row 3 is at most 3 times the larger of
rows 1 and 2, plus 0.000001; and row 4 is at least 10 times row 3. `CHECK` means the numbers need a closer look,
not necessarily that there is a bug.

In a CPU test with a tiny model, the correct script gave `PASS` (row 3: 1.1e-06, row 4: 1.3e-01), and a copy with
DDP removed on purpose gave `CHECK`.

**This check does not run the patched training loop.** It uses the real model, loss and image loader but sets up
DDP itself. It says nothing about the sampler, seeds, weight updates, EMA, checkpoints or speed.

### 7.1 Result on 2 L40S
Job 1470943 on `easley055`, PyTorch 2.2.2, batch 8, the authors' weights; it ran for 53 s. Images (positions in
the training set): 0, 1651, 3302, 4953, 6604, 8255, 9906, 11557. Time steps: 99, 899, 299, 699, 499, 199, 799,
999.

**A: default precision, as in training (TF32 on for convolutions)**

| Compared with 1 GPU, full batch | Overall | Worst sizeable tensor |
|---|---|---|
| 1) the same run again | 6.8e-09 | 3.9e-07 |
| 2) 1 GPU, two halves of 4 | 3.9e-03 | 1.5e-02 |
| 3) DDP, 4 + 4 | 3.9e-03 | 1.5e-02 |
| 4) DDP, 6 + 2 (wrong on purpose) | 2.8e-01 | 4.5e-01 |

**B: full 32-bit (TF32 off)**

| Compared with 1 GPU, full batch | Overall | Worst sizeable tensor |
|---|---|---|
| 1) the same run again | 4.3e-08 | 5.9e-06 |
| 2) 1 GPU, two halves of 4 | 1.3e-05 | 4.5e-05 |
| 3) DDP, 4 + 4 | 1.3e-05 | 4.5e-05 |
| 4) DDP, 6 + 2 (wrong on purpose) | 2.8e-01 | 4.5e-01 |

Both settings gave `PASS`, both ranks had the same total gradient size, and peak GPU memory on rank 0 was
22.8 GiB (this check has no optimizer or EMA, so do not compare it with training memory).

**How to read it:**
- **DDP matched the two-halves run** to the two digits shown, in both settings. At this precision, DDP added no
  difference beyond that of splitting the batch.
- In A, rows 2 and 3 differ from the full batch by about **0.39%** of the gradient's size. This appears **without
  DDP** too (row 2). Turning TF32 off made it about 300 times smaller (computed), so it comes from the lower
  precision when the batch is split. Whether it affects image quality has **not** been tested.
- Row 4 is about 72 times row 3 in A, and about 20,000 times in B (computed): the check can spot a wrong
  weighting.
- This is one set of 8 images, one set of weights, noise and time steps, on one node.

## 8. GPU checks 2 and 3: save, resume and score
This runs the **patched training loop** on 2 L40S, total batch 12: a new run to step 100, a stop, then a resume
to step 150. A second job then scores the step-150 checkpoint with the **original 1-GPU code**.

```bash
cd ~/ECE_551_problems_ML/slurm && JID=$(sbatch --parsable ddp_train_check.sh) && echo "training job $JID" && sbatch --dependency=afterok:$JID --export=ALL,DOC=ddp_check_$JID,CKPTS=150,STRIDE=10 eval_checkpoints.sh
```

The scoring job waits for the training job. If training fails, it stays pending: cancel it with `scancel`. When
both have left `squeue --me`:

```bash
cd ~/ECE_551_problems_ML/slurm && cat "$(ls -t ddp-train-*.out | head -1)"
```

```bash
cd ~/ECE_551_problems_ML/slurm && cat eval_ddp_check_*.csv
```

**Result**, training job 1514491 on `easley057` (shortened):

```text
  PASS  log has steps 1 to 150, once each and in order  (150 step lines)
  PASS  every logged loss is a finite number
  PASS  ckpt_100: optimizer has made 100 updates  (found [100])
  PASS  ckpt_150: optimizer has made 150 updates  (found [150])
  PASS  ckpt_150: model names start with 'module.'
  PASS  ckpt_150: EMA names have no 'module.'
  PASS  weights changed after resuming
  PASS  ckpt.pth points to ckpt_150.pth  (ckpt_150.pth)
OVERALL: PASS
```

| What was seen | Value |
|---|---|
| Loss at steps 1, 2, 3 | 71,584, 60,716, 53,186 |
| Loss at steps 148, 149, 150 | 1,485, 10,834, 1,045 (a batch with an image at time step 0 gives a much larger loss) |
| Memory per GPU while training | about 22,500 MiB on both, before and after resuming |
| Score of step 150 on 1 GPU (job 1514492) | PSNR 4.18, SSIM 0.0014 |

**The score is meant to be bad.** Scoring uses the averaged (EMA) weights, and after 150 steps those are still
about 86% the random starting weights (0.999^150, computed). The score shows only that the 1-GPU code can load
and run a checkpoint saved by DDP.

The two checkpoints take about 3.4 GB of scratch. Once you have checked the results, you can delete the run
folder, `~/carc-scratch/fastddpm-exp/logs/ddp_check_<job ID>`.

## 9. Step 5: how fast is it?
[slurm/ddp_bench.sh](../slurm/ddp_bench.sh) trains 300 steps and takes the **median seconds per step** after
step 30. Each job does this twice, with `cudnn.benchmark` on and then off.

```bash
cd ~/ECE_551_problems_ML/slurm && sbatch ddp_bench.sh && sbatch --partition=l40s --gres=gpu:l40s:2 ddp_bench.sh
```

When both have left `squeue --me`:

```bash
cd ~/ECE_551_problems_ML/slurm && grep -h RESULT ddp-bench-*.out
```

| Seconds per step | 1 GPU | `DataParallel`, 2 GPUs, setting off | **DDP, 2 GPUs** | DDP speed-up over 1 GPU |
|---|---|---|---|---|
| L40S, total batch 12 | 0.762 | 0.501 | **0.405** | **1.88x** |
| H100, total batch 16 | 0.342 | 0.268 | **0.191** | **1.79x** |

**Speed-up** is the time on 1 GPU divided by the time on 2; a perfect result would be 2x. The DDP and 1-GPU
times are with the setting on. Each is one run. Memory, the setting-off times and the limits are in
[multi_gpu_results.md](multi_gpu_results.md), section 6.

## 10. Step 6: train for real and compare
[slurm/ddp_train.sh](../slurm/ddp_train.sh) trains with DDP on 2 H100 the same way as the 1-GPU baseline:

| Same as the baseline | Different |
|---|---|
| total batch 16, lr 2e-5, 10 uniform time steps, a checkpoint every 25,000 steps, `cudnn.benchmark` on | 8 images on each of 2 GPUs; the image order and random noise |

Submit training to step 25,000, with scoring queued behind it:

```bash
cd ~/ECE_551_problems_ML/slurm && JID=$(sbatch --parsable ddp_train.sh) && echo "training job $JID" && sbatch --dependency=afterok:$JID --export=ALL,DOC=ddp_bs16_lr2e-5,CKPTS=25000,STRIDE=10 eval_checkpoints.sh
```

At 0.191 s per step, 25,000 steps take about 80 minutes (computed; start-up and saving not counted). When both
jobs have finished:

```bash
cd ~/ECE_551_problems_ML/slurm && cat "$(ls -t ddp-run-*.out | head -1)"
```

```bash
cd ~/ECE_551_problems_ML/slurm && cat eval_ddp_bs16_lr2e-5.csv
```

- **Loss:** the job ends with a table of the average loss in ten blocks of steps, baseline next to DDP. Look for
  both columns falling together. With DDP the log holds rank 0's 8 images of each step only, so single steps
  and short stretches are noisier.
- **To go on to 100,000:** `TOTAL=100000 sbatch ddp_train.sh` resumes the same run. Then score with
  `--export="ALL,DOC=ddp_bs16_lr2e-5,CKPTS=50000 75000 100000,STRIDE=10"`.

### 10.1 Result to 100,000 steps
**Loss, first 25,000 steps:** the DDP block averages were between 3% below and 4% above the baseline's.

**Scores** on the 355-image test subset
([eval_ddp_bs16_lr2e-5.csv](results/eval_ddp_bs16_lr2e-5.csv)):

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

To get the times from your own logs:

```bash
python3 - <<'EOF'
import datetime, os, re
for name in ("baseline_bs16_lr2e-5", "ddp_bs16_lr2e-5"):
    when = {}
    for line in open(os.path.expanduser(f"~/carc-scratch/fastddpm-exp/logs/{name}/stdout.txt")):
        m = re.search(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) - step: (\d+),", line)
        if m:
            when[int(m.group(2))] = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f")
    total, counted = 0.0, 0
    print(name)
    for s in range(2, 100001):
        if s in when and s - 1 in when:
            gap = (when[s] - when[s - 1]).total_seconds()
            if 0 <= gap < 60:          # longer gaps are restarts and queue waits
                total += gap
                counted += 1
        if s % 25000 == 0:
            print(f"  to step {s:>6}: {total / 3600:5.2f} h  ({total / max(counted, 1):.3f} s per step, {counted} steps timed)")
EOF
```

- **DDP follows the baseline's curve, a little behind at all four points.** The gap went from about 1.2 dB at
  50,000 steps to about 0.5 dB at 75,000 and 100,000.
- **In steps,** 0.46 dB is about 3,000 steps of the baseline's progress at that stage (computed).
- **In time,** 100,000 steps took 5.37 h with DDP and 9.59 h on 1 GPU, 1.79x faster (0.193 against 0.345 s per
  step). DDP held 2 cards, so it used 10.7 GPU-hours against 9.6. After 5.37 h, the 1-GPU run would be near
  step 56,000, about 25 dB (interpolated).
- **Not shown:** that the two are equal, or that DDP is worse. There is one run of each, the four points come
  from the same run, and run-to-run variation has not been measured.

## 11. Status and limits

| Item | Status |
|---|---|
| Step 1, 2 L40S on one node | **run**, from a copy of the script outside the repo |
| Step 2, 2 L40S on one node | **run** (job 1470665), from a copy outside the repo |
| The repo copies of the step 1 and step 2 scripts | **not yet run on Easley**; the step 2 copy gave the expected results in a CPU test |
| `verify_gpus.sh` from the repo, 2 and 1 L40S | **run** (jobs 1470694 and 1470695, `easley056`); both gave the expected verdict |
| `verify_gpus.sh` `SHARING` and `UNCLEAR` verdicts | seen only in a CPU test with a stand-in for the GPU driver |
| Step 3, login node | **run**, from a copy outside the repo with the same code; output matched the Mac |
| Step 4: separate patched copy on Easley | **made**; fingerprints match |
| GPU check 1: real-model gradient, 2 L40S | **passed** (job 1470943, section 7.1) |
| GPU check 2: score a checkpoint saved by DDP | **passed** (job 1514492, section 8) |
| GPU check 3: save and resume on GPUs | **passed** (job 1514491, section 8) |
| Step 5: DDP speed, 2 L40S and 2 H100 | **measured** (jobs 1514516 and 1514515, section 9) |
| Step 6: DDP to 100,000 steps on 2 H100 | **run** (jobs 1514537 and 1514678); 32.02 dB against 32.49 dB (section 10.1) |
| 3 or more GPUs, more than one node | not run |

- Step 2 uses a **tiny model with 64-bit numbers**. It does not show that Fast-DDPM is correct under DDP.
- **Quality rests on one run of each method,** up to 100,000 steps. The baseline went on to 500,000 steps
  (37.457 dB); DDP has not.
