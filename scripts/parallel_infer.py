#!/usr/bin/env python
"""Multi-GPU Fast-DDPM inference by sharding the test set: one process per GPU, no communication.

Launched by torchrun (slurm/infer_multi_gpu.sh does this). torchrun starts one copy of this script per
GPU and tells each copy who it is through environment variables:

    RANK        this process's number in the whole job (0 .. WORLD_SIZE-1)
    LOCAL_RANK  its number on its own node; used to choose the GPU
    WORLD_SIZE  how many processes there are

Rank k takes the images whose id leaves remainder k when divided by WORLD_SIZE (ids 0, 1, 2, ... follow
the sorted file list). Each rank loads its own copy of the model on its own GPU, denoises its images in
batches, and writes shard_<k>_of_<N>.csv. A second call with --merge puts the per-image rows back together,
checks that every image appears exactly once, and averages PSNR and SSIM over the images (not over shards).

It uses the repo's model and PSNR code and changes nothing in the repo. Two things differ from
`fast_ddpm_main.py --sample`:
  * the sampler is written here, because the repo's sg_generalized_steps moves tensors to 'cuda' (GPU 0);
  * each image's starting noise comes from a generator seeded with SEED + id, so an image gets the same noise
    on any number of GPUs. (The repo draws one noise stream in order, so its numbers can differ slightly.)

Run from the fast-ddpm folder:
    torchrun --standalone --nproc_per_node=2 ../scripts/parallel_infer.py --config configs/ldfd_linear.yml \
        --ckpt <ckpt.pth> --data <LD_FD_CT_test> --out <folder>
    python ../scripts/parallel_infer.py --merge <folder> [--ref <folder of a 1-GPU run>]
"""
import argparse
import csv
import glob
import json
import os
import re
import socket
import sys
import time

import numpy as np

SEED = 1244


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ldfd_linear.yml")
    ap.add_argument("--ckpt")
    ap.add_argument("--data", help="test image folder with *_ld.png / *_fd.png pairs")
    ap.add_argument("--out", help="folder for the per-shard results")
    ap.add_argument("--stride", type=int, default=10, help="keep slices whose number is a multiple of this (1 = all)")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N images (0 = no limit)")
    ap.add_argument("--batch", type=int, default=8, help="images per GPU per model call")
    ap.add_argument("--timesteps", type=int, default=10)
    ap.add_argument("--merge", help="merge the shard files in this folder")
    ap.add_argument("--ref", help="with --merge: folder of a reference run (normally 1 GPU) to compare with")
    return ap.parse_args()


def list_images(dataroot, stride, limit):
    # the same file listing as the repo's loader (datasets/sr_util.py), so ids match its order
    paths = sorted(glob.glob(dataroot + "**/**/*ld.png", recursive=True))
    if stride > 1:     # the same subset rule as slurm/eval_checkpoints.sh: slice number divisible by stride
        paths = [p for p in paths
                 if (m := re.search(r"_(\d+)_ld\.png$", p)) and int(m.group(1)) % stride == 0]
    return paths[:limit] if limit else paths


def to_ns(obj):
    return argparse.Namespace(**{k: to_ns(v) for k, v in obj.items()}) if isinstance(obj, dict) else obj


# ------------------------------------------------------------------------------------------ one rank
def run_rank(args):
    t_process = time.time()
    sys.path.insert(0, os.getcwd())                       # the repo's modules (run from the fast-ddpm folder)
    import torch
    import yaml
    from PIL import Image
    from skimage.metrics import structural_similarity as ssim
    from models.diffusion import Model
    from functions.losses import calculate_psnr

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local)                      # this process uses one GPU: the one with its local rank
        device = torch.device(f"cuda:{local}")
        gpu_name = torch.cuda.get_device_name(local)
    else:
        device, gpu_name = torch.device("cpu"), "CPU (no GPU found)"
    host = socket.gethostname()
    print(f"[rank {rank}/{world}] host={host} local_rank={local} device={device} gpu={gpu_name} "
          f"job={os.environ.get('SLURM_JOB_ID', '-')}", flush=True)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    paths = list_images(args.data, args.stride, args.limit)
    assert paths, f"no images under {args.data} (stride {args.stride})"
    ids = list(range(rank, len(paths), world))            # this rank's shard
    print(f"[rank {rank}] takes {len(ids)} of {len(paths)} images: ids {ids[:4]}{' ...' if len(ids) > 4 else ''}", flush=True)

    # model: same loading as the repo's sampling (strip DataParallel's "module." prefix, then apply EMA weights)
    config = to_ns(yaml.safe_load(open(args.config)))
    size = config.data.image_size
    net = Model(config)
    states = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net.load_state_dict({k.replace("module.", "", 1): v for k, v in states[0].items()}, strict=True)
    ema = {k.replace("module.", "", 1): v for k, v in states[-1].items()}
    n_ema = 0
    for name, p in net.named_parameters():
        if name in ema:
            p.data.copy_(ema[name])
            n_ema += 1
    assert n_ema == sum(1 for _ in net.named_parameters()), f"EMA weights matched only {n_ema} parameters"
    net.to(device).eval()
    betas = torch.linspace(config.diffusion.beta_start, config.diffusion.beta_end,
                           config.diffusion.num_diffusion_timesteps, dtype=torch.float64).float().to(device)

    def load(path):
        return np.asarray(Image.open(path).convert("L").resize((size, size)), dtype=np.float32) / 255.0

    ld = np.stack([load(paths[i]) for i in ids]) if ids else np.zeros((0, size, size), np.float32)
    fd = [load(paths[i][:-len("ld.png")] + "fd.png") for i in ids]
    t_ready = time.time()

    skip = config.diffusion.num_diffusion_timesteps // args.timesteps      # the repo's uniform scheduler
    seq = list(range(-1, config.diffusion.num_diffusion_timesteps, skip))
    seq[0] = 0

    def compute_alpha(t):
        beta = torch.cat([torch.zeros(1, device=betas.device), betas])
        return (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)

    @torch.no_grad()
    def denoise(batch_ids, batch_ld):
        x_img = torch.from_numpy(batch_ld)[:, None].to(device) * 2 - 1     # condition image in [-1, 1]
        x = torch.cat([torch.randn(1, 1, size, size, generator=torch.Generator().manual_seed(SEED + i))
                       for i in batch_ids]).to(device)                     # per-image starting noise
        n = x.size(0)
        for i, j in zip(reversed(seq), reversed([-1] + seq[:-1])):         # deterministic DDIM (eta = 0)
            t = torch.full((n,), float(i), device=device)
            at = compute_alpha(t.long())
            at_next = compute_alpha(torch.full((n,), j, device=device, dtype=torch.long))
            et = net(torch.cat([x_img, x], dim=1), t)
            x0 = (x - et * (1 - at).sqrt()) / at.sqrt()
            x = at_next.sqrt() * x0 + (1 - at_next).sqrt() * et
        return torch.clamp((x + 1) / 2, 0, 1)[:, 0].float().cpu().numpy()

    if ids:
        denoise(ids[:args.batch], ld[:args.batch])        # warm-up call, not timed
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync()
    t_start = time.time()
    outputs = []
    for s in range(0, len(ids), args.batch):
        outputs.extend(denoise(ids[s:s + args.batch], ld[s:s + args.batch]))
    sync()
    t_end = time.time()

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"shard_{rank}_of_{world}")
    with open(stem + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "name", "rank", "psnr", "ssim"])
        for i, out, gt in zip(ids, outputs, fd):          # scored like the repo: both images on a 0..255 scale
            a, b = out * 255, gt * 255
            w.writerow([i, os.path.basename(paths[i]), rank,
                        calculate_psnr(a, b), ssim(b, a, data_range=255)])
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
    info = dict(rank=rank, world=world, local_rank=local, host=host, gpu=gpu_name, images=len(ids),
                total_images=len(paths), batch=args.batch, timesteps=args.timesteps, stride=args.stride,
                t_start=t_start, t_end=t_end, infer_s=t_end - t_start, setup_s=t_ready - t_process,
                peak_mem_MiB=round(peak))
    with open(stem + ".json", "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"[rank {rank}] done: {len(ids)} images in {t_end - t_start:.1f} s of sampling "
          f"(start-up before that {t_ready - t_process:.1f} s, peak GPU memory {peak:,.0f} MiB)", flush=True)


# ------------------------------------------------------------------------------------------ merge
def merge(folder, ref=None):
    infos = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(folder, "shard_*.json")))]
    if not infos:
        sys.exit(f"ERROR: no shard files in {folder}")
    world, total = infos[0]["world"], infos[0]["total_images"]
    if sorted(i["rank"] for i in infos) != list(range(world)):
        sys.exit(f"ERROR: expected shards 0..{world - 1}, found {sorted(i['rank'] for i in infos)} (did a rank crash?)")
    rows = []
    for i in infos:
        rows += list(csv.DictReader(open(os.path.join(folder, f"shard_{i['rank']}_of_{world}.csv"))))
    rows.sort(key=lambda r: int(r["id"]))
    if [int(r["id"]) for r in rows] != list(range(total)):
        sys.exit(f"ERROR: the merged ids are not exactly 0..{total - 1} ({len(rows)} rows)")
    with open(os.path.join(folder, "merged.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "name", "rank", "psnr", "ssim"])
        w.writeheader()
        w.writerows(rows)

    psnr = np.array([float(r["psnr"]) for r in rows])
    ssims = np.array([float(r["ssim"]) for r in rows])
    # all ranks run on one node here, so their clocks agree: the parallel time runs from the first start to the last end
    span = max(i["t_end"] for i in infos) - min(i["t_start"] for i in infos)
    hosts = sorted({i["host"] for i in infos})
    summary = dict(gpus=world, nodes=len(hosts), hosts=hosts, gpu_model=infos[0]["gpu"], images=total,
                   batch_per_gpu=infos[0]["batch"], timesteps=infos[0]["timesteps"], stride=infos[0]["stride"],
                   sampling_s=span, images_per_s=total / span, psnr=float(psnr.mean()), ssim=float(ssims.mean()),
                   per_rank_sampling_s={i["rank"]: round(i["infer_s"], 2) for i in infos},
                   max_startup_s=max(i["setup_s"] for i in infos))
    json.dump(summary, open(os.path.join(folder, "summary.json"), "w"), indent=1)

    print(f"=== merged {world} shard(s): every one of the {total} images appears exactly once ===")
    for i in sorted(infos, key=lambda x: x["rank"]):
        print(f"  rank {i['rank']} on {i['host']} GPU {i['local_rank']} ({i['gpu']}): "
              f"{i['images']} images, {i['infer_s']:.1f} s, peak {i['peak_mem_MiB']:,} MiB")
    line = (f"gpus={world} nodes={len(hosts)} images={total} batch_per_gpu={infos[0]['batch']} "
            f"timesteps={infos[0]['timesteps']} sampling_s={span:.1f} images_per_s={total / span:.2f} "
            f"psnr={psnr.mean():.4f} ssim={ssims.mean():.5f}")
    print(line)
    open(os.path.join(folder, "result.txt"), "w").write(line + "\n")

    if ref:
        base = json.load(open(os.path.join(ref, "summary.json")))
        old = {int(r["id"]): r for r in csv.DictReader(open(os.path.join(ref, "merged.csv")))}
        same_set = len(old) == total and all(old.get(int(r["id"]), {}).get("name") == r["name"] for r in rows)
        if not same_set:
            print("WARNING: the reference run used a different image set; no comparison made")
            return
        d = np.abs(psnr - np.array([float(old[int(r["id"])]["psnr"]) for r in rows]))
        speedup = base["sampling_s"] / span
        ratio = world / base["gpus"]
        print(f"--- compared with {ref} ({base['gpus']} GPU) ---")
        print(f"  speed-up {speedup:.2f}x with {ratio:g}x the GPUs -> efficiency {speedup / ratio:.2f}")
        print(f"  quality: mean PSNR {base['psnr']:.4f} -> {psnr.mean():.4f}; largest per-image PSNR difference {d.max():.4f} dB")
        if base["gpu_model"] != infos[0]["gpu"] or base["batch_per_gpu"] != infos[0]["batch"]:
            print("  note: the reference used a different GPU model or batch size, so the speed-up mixes two effects")


if __name__ == "__main__":
    a = parse_args()
    if a.merge:
        merge(a.merge, a.ref)
    else:
        assert a.ckpt and a.data and a.out, "--ckpt, --data and --out are required"
        run_rank(a)
