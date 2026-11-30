# Shows which PHYSICAL GPU each torchrun process is using, by asking the NVIDIA driver.
# Single node only. Run it through slurm/verify_gpus.sh; see docs/ddp_tutorial.md.
import os, socket, subprocess
import torch, torch.distributed as dist

dist.init_process_group(backend="nccl")
rank, world = dist.get_rank(), dist.get_world_size()
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)

# use the GPU once, so the driver lists this process on it
x = torch.ones(1, device="cuda")
dist.all_reduce(x)

# every process tells the others its node, process ID and local rank
info = [None] * world
dist.all_gather_object(info, (socket.gethostname(), os.getpid(), local_rank))

if rank == 0:
    assert len({host for host, _, _ in info}) == 1, "this check is for one node only"
    # ask the driver which GPU each process ID is on (the other ranks wait at the barrier below)
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    gpus_of = {}
    for line in out.splitlines():
        pid, uuid = [part.strip() for part in line.split(",")]
        gpus_of.setdefault(int(pid), set()).add(uuid)

    used, clean = set(), True
    for r, (host, pid, lr) in enumerate(info):
        mine = sorted(gpus_of.get(pid, []))
        clean = clean and len(mine) == 1          # found, and on exactly one GPU
        used.update(mine)
        print(f"rank {r} local_rank {lr} node {host} pid {pid} -> {', '.join(mine) or 'NOT FOUND'}")

    if not clean:
        print("VERDICT: UNCLEAR, a process was not found or is on more than one GPU. Driver list:")
        print(out)
    elif len(used) < world:
        print(f"VERDICT: SHARING, {world} processes on only {len(used)} GPU(s)")
    else:
        print(f"VERDICT: {world} process(es) on {len(used)} different GPU(s), 1 node")

dist.barrier()
dist.destroy_process_group()
