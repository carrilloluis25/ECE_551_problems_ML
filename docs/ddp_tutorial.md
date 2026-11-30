# DDP tutorial, steps 1 and 2

A first start on multi-GPU computing on Easley:
- **Step 1:** two GPUs, one process each, that exchange data.
- **How to check** that a job really used 2 GPUs and not 1.
- **Step 2:** check that DDP on 2 GPUs computes the same gradient as one batch without DDP.

Neither step trains Fast-DDPM or measures speed. Background on `torchrun`, `DataParallel` and DDP is in
[multi_gpu_background.md](multi_gpu_background.md).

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

The commands for steps 1 and 2 use full paths, so you can submit them from any folder. If you keep a script
somewhere else, change the path in the command. Output files go to your home folder.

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
| Equal image counts per rank | to come: `DistributedSampler` |

## 5. Status and limits

| Item | Status |
|---|---|
| Step 1, 2 L40S on one node | **run**, from a copy of the script outside the repo |
| Step 2, 2 L40S on one node | **run** (job 1470665), from a copy outside the repo |
| The repo copies of both scripts | **not yet run on Easley**; the step 2 copy gave the expected results in a CPU test |
| `verify_gpus.sh` from the repo, 2 and 1 L40S | **run** (jobs 1470694 and 1470695, `easley056`); both gave the expected verdict |
| `verify_gpus.sh` `SHARING` and `UNCLEAR` verdicts | seen only in a CPU test with a stand-in for the GPU driver |
| 3 or more GPUs, H100, more than one node | not run with these scripts |

- Step 2 uses a **tiny model with 64-bit numbers**. It does not show that Fast-DDPM is correct under DDP. Fast-DDPM
  trains with 32-bit numbers, so its check will need a looser limit.
- Training also needs **different noise on each rank**. Step 2 shares one seed only so that every rank builds the
  same test data.
- No speed has been measured under DDP.

**Next, step 3:** check how `DistributedSampler` splits the dataset between ranks.
