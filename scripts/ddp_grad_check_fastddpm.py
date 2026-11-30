# GPU check 1: for the REAL Fast-DDPM model, does DDP on 2 GPUs give the same gradient as 1 GPU?
# Both get the same weights, images, noise and time steps. Nothing is trained or saved.
# Run from the patched code folder (~/fast-ddpm-ddp) with 2 processes: see slurm/ddp_grad_check.sh.
import argparse, os, sys

sys.path.insert(0, os.getcwd())                 # import Fast-DDPM from the folder we run in
import torch, yaml
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from models.diffusion import Model
from functions.losses import loss_registry
from datasets.LDFDCT import LDFDCT
from runners.diffusion import get_beta_schedule


def to_namespace(d):
    n = argparse.Namespace()
    for k, v in d.items():
        setattr(n, k, to_namespace(v) if isinstance(v, dict) else v)
    return n


parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/ldfd_train_smoke.yml")
parser.add_argument("--ckpt", default=os.path.expanduser(
    "~/carc-scratch/fastddpm-exp/logs/ldfdct_smoke_test/ckpt_1.pth"),
    help="trained weights to test with (the authors' checkpoint); 'none' = random weights")
parser.add_argument("--batch", type=int, default=8, help="total images; must divide by 4")
args = parser.parse_args()
B = args.batch
assert B % 4 == 0, "--batch must be a multiple of 4"

dist.init_process_group(backend="nccl")
rank, world = dist.get_rank(), dist.get_world_size()
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)
assert world == 2, "run with 2 processes (2 GPUs)"
torch.backends.cudnn.benchmark = False          # less run-to-run variation

config = to_namespace(yaml.safe_load(open(args.config)))
config.device = device

# the SAME inputs in every process: images spread across the training set, fixed noise and time steps
dataset = LDFDCT(config.data.train_dataroot, config.data.image_size, split="val")   # "val" = no random flips
picks = [i * (len(dataset) // B) for i in range(B)]
items = [dataset[i] for i in picks]
x_img = torch.stack([it["LD"] for it in items]).to(device)
x_gt = torch.stack([it["FD"] for it in items]).to(device)
noise = torch.randn(x_gt.shape, generator=torch.Generator().manual_seed(123)).to(device)
time_points = torch.arange(-1, 1000, 100)
time_points[0] = 0                              # the time points training uses: 0, 99, 199, ..., 999
pattern = [1, 9, 3, 7, 5, 2, 8, 10]
t = time_points[torch.tensor([pattern[i % len(pattern)] for i in range(B)])].to(device)
betas = torch.from_numpy(get_beta_schedule(
    beta_schedule=config.diffusion.beta_schedule, beta_start=config.diffusion.beta_start,
    beta_end=config.diffusion.beta_end,
    num_diffusion_timesteps=config.diffusion.num_diffusion_timesteps)).float().to(device)

torch.manual_seed(0)
model = Model(config).to(device)
if args.ckpt != "none":
    weights = torch.load(args.ckpt, map_location="cpu", weights_only=False)[0]
    model.load_state_dict({k[len("module."):] if k.startswith("module.") else k: v for k, v in weights.items()})
model.train()


def backward(net, part, scale=1.0):
    loss = loss_registry[config.model.type](net, x_img[part], x_gt[part], t[part], noise[part], betas)
    (loss * scale).backward()


def take_gradients():
    grads = [p.grad.detach().float().cpu().clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    return grads


def one_gpu_full_batch():
    backward(model, slice(0, B))
    return take_gradients()


def one_gpu_two_halves():                       # same maths as 2 GPUs, but no DDP and no second GPU
    backward(model, slice(0, B // 2), 0.5)
    backward(model, slice(B // 2, B), 0.5)
    return take_gradients()


def ddp_split(ddp_model, sizes):
    start = sum(sizes[:rank])
    backward(ddp_model, slice(start, start + sizes[rank]))
    return take_gradients()


def difference(grads, reference):
    """(overall relative difference, worst relative difference among the tensors with a sizeable gradient)"""
    pairs = [(((g.double() - r.double()) ** 2).sum().item(), (r.double() ** 2).sum().item())
             for g, r in zip(grads, reference)]
    total = sum(n for _, n in pairs)
    # skip tensors whose gradient is almost zero (under 0.01% of the whole gradient's size):
    # there, harmless rounding looks like a huge RELATIVE error. They still count in the overall number.
    sizeable = [(d / n) ** 0.5 for d, n in pairs if n > 1e-8 * total]
    return (sum(d for d, _ in pairs) / total) ** 0.5, max(sizeable)


default_tf32 = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
settings = [("A: default precision, as in training (TF32 for convolutions: %s)" % default_tf32[0], default_tf32),
            ("B: full 32-bit (TF32 off)", (False, False))]

if rank == 0:
    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(device)} | batch {B} | "
          f"parameters {sum(p.numel() for p in model.parameters()):,} | weights: {args.ckpt}")
    print(f"images {picks} | time steps {t.tolist()}", flush=True)

# first everything WITHOUT DDP, for both precision settings (before the model is wrapped)
single = []
for _, (conv, matmul) in settings:
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = conv, matmul
    reference = one_gpu_full_batch()
    single.append((reference, difference(one_gpu_full_batch(), reference),
                   difference(one_gpu_two_halves(), reference)))

ddp_model = DDP(model, device_ids=[local_rank])
verdicts = []
for (name, (conv, matmul)), (reference, repeat, halves) in zip(settings, single):
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = conv, matmul
    right = ddp_split(ddp_model, [B // 2, B // 2])
    same_on_ranks = [None] * world
    dist.all_gather_object(same_on_ranks, sum(g.double().abs().sum().item() for g in right))
    right = difference(right, reference)
    wrong = difference(ddp_split(ddp_model, [3 * B // 4, B // 4]), reference)
    ranks_match = len(set(same_on_ranks)) == 1
    # chosen pass rule: DDP is about as close as two halves on 1 GPU, and the wrong split is far worse
    passed = ranks_match and right[0] <= 3 * max(repeat[0], halves[0]) + 1e-6 and wrong[0] >= 10 * right[0]
    verdicts.append(passed)
    if rank == 0:
        print(f"\n{name}")
        print(f"  {'compared with 1 GPU, full batch':44s} {'overall':>9s} {'worst sizeable tensor':>22s}")
        for label, (overall, worst) in [("1) the same run again", repeat),
                                        (f"2) 1 GPU, two halves of {B // 2}", halves),
                                        (f"3) DDP, {B // 2} + {B // 2} images", right),
                                        (f"4) DDP, {3 * B // 4} + {B // 4} images (wrong on purpose)", wrong)]:
            print(f"  {label:44s} {overall:9.1e} {worst:22.1e}")
        print(f"  both ranks hold the same DDP gradient: {ranks_match}")
        print(f"  VERDICT: {'PASS' if passed else 'CHECK (look at the numbers)'}", flush=True)

if rank == 0:
    print(f"\npeak GPU memory on rank 0: {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB")
    print("OVERALL:", "PASS" if all(verdicts) else "CHECK")
dist.destroy_process_group()
