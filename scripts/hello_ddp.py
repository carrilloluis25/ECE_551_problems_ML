# The smallest multi-GPU program: one process per GPU, each adds its number to a shared total.
# Run it with torchrun; see docs/ddp_tutorial.md.
import os, socket
import torch, torch.distributed as dist

# Join the process group. torchrun supplies the connection settings; NCCL moves data between NVIDIA GPUs.
dist.init_process_group(backend="nccl")

rank = dist.get_rank()                      # this process's number in the whole job: 0 .. world-1
local_rank = int(os.environ["LOCAL_RANK"])  # its number on this node; stops with KeyError if not set
world = dist.get_world_size()               # how many processes there are in total

torch.cuda.set_device(local_rank)           # one GPU per process; do this before creating GPU tensors
print(f"rank {rank}/{world} local_rank {local_rank} host {socket.gethostname()} "
      f"gpu cuda:{torch.cuda.current_device()}", flush=True)
x = torch.tensor([rank + 1.0], device="cuda")   # rank 0 holds 1, rank 1 holds 2, ...

# Add x over all ranks. The total replaces x on EVERY rank, and every rank must make this call.
dist.all_reduce(x, op=dist.ReduceOp.SUM)
print(f"rank {rank}: got {x.item()}, expected {world * (world + 1) / 2}", flush=True)

dist.destroy_process_group()                # shut down cleanly
