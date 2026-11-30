# Step 2: is the gradient from 2 GPUs the same as from 1 GPU with all 8 images?
# Run with torchrun; add 6,2 after the file name for the unequal split. See docs/ddp_tutorial.md.
import copy, os, sys
import torch, torch.distributed as dist, torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

# how many images each rank gets: "4,4" unless you give something else, such as "6,2"
sizes = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "4,4").split(",")]

dist.init_process_group(backend="nccl")
rank, world = dist.get_rank(), dist.get_world_size()
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
assert len(sizes) == world and sum(sizes) == 8, "give one size per rank, adding up to 8"

# every rank builds the SAME 8 images and starting weights (same seed on purpose)
torch.manual_seed(0)
images = torch.randn(8, 2, 16, 16, dtype=torch.float64).cuda()   # 2 channels, like Fast-DDPM's input
noise = torch.randn(8, 1, 16, 16, dtype=torch.float64).cuda()    # what the model should predict
model = nn.Sequential(nn.Conv2d(2, 8, 3, padding=1), nn.GroupNorm(4, 8), nn.SiLU(),
                      nn.Conv2d(8, 1, 3, padding=1)).double().cuda()

def loss_fn(output, target):
    # Fast-DDPM's loss: add squared errors over each image's pixels, then average over the images
    return (target - output).square().sum(dim=(1, 2, 3)).mean(dim=0)

# the right answer: all 8 images in one batch, without DDP
reference = copy.deepcopy(model)
loss_fn(reference(images), noise).backward()

# this rank's share: it starts after the images taken by the ranks before it
# (with 4,4: rank 0 gets images 0-3 and rank 1 gets images 4-7)
start = sum(sizes[:rank])
my_images = images[start:start + sizes[rank]]
my_noise = noise[start:start + sizes[rank]]
assert len(my_images) == len(my_noise) == sizes[rank], "wrong number of images for this rank"

# wrap the model in DDP, on this process's GPU (local_rank = its number on this node)
ddp_model = DDP(model, device_ids=[local_rank])

# forward through ddp_model (not model), so that backward() averages the gradients over the ranks
loss_fn(ddp_model(my_images), my_noise).backward()


# compare every gradient with the right answer
worst = max(((p.grad - q.grad).abs().max() / q.grad.abs().max()).item()
            for p, q in zip(model.parameters(), reference.parameters()))
print(f"rank {rank}: images {start} to {start + sizes[rank] - 1} | "
      f"largest relative gradient difference {worst:.1e} | {'PASS' if worst < 1e-9 else 'FAIL'}", flush=True)
dist.destroy_process_group()
