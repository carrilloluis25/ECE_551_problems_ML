#!/usr/bin/env python3
"""Package Fast-DDPM test results into a small zip for the Colab viewer.

Usage: python pack_results.py <images_fid folder> <sample_dataroot> <out.zip> [n=16]

The sampler saves only <ckpt>_<id>_pt.png (generated) and <ckpt>_<id>_gt.png
(ground truth). The low-dose input is not saved, but <id> is the position in the
loader's file list (shuffle=False), so it is recovered by repeating the loader's
glob on <sample_dataroot>. Pass the same string as the config's sample_dataroot:
the loader globs "<path>**/**/*ld.png" with no slash in between.

The zip holds manifest.csv (PSNR / SSIM for EVERY image, recomputed from the
PNGs) and the ld / pt / gt triple for n of them: the n/4 worst, the n/4 best and
the rest spread across the test set. Each gt is checked against its full-dose
file, so a wrong pairing is reported instead of shown.
"""
import csv
import glob
import io
import os
import re
import sys
import zipfile

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

folder, dataroot, out = sys.argv[1], sys.argv[2], sys.argv[3]
n_keep = int(sys.argv[4]) if len(sys.argv) > 4 else 16
SIZE = 256

ld_paths = sorted(glob.glob(dataroot + "**/**/*ld.png", recursive=True))   # same call as the LDFDCT loader
assert ld_paths, f"no *ld.png under {dataroot}"

def load(path, resize=False):
    img = Image.open(path).convert("L")
    if resize:
        img = img.resize((SIZE, SIZE))
    return img

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 20 * np.log10(255.0 / np.sqrt(mse))

rows = []
for pt in sorted(glob.glob(os.path.join(folder, "*_pt.png"))):
    m = re.match(r"(.+)_(\d+)_pt\.png$", os.path.basename(pt))
    gt = pt[:-len("_pt.png")] + "_gt.png"
    if not m or not os.path.exists(gt):
        continue
    ckpt, idx = m.group(1), int(m.group(2))
    if idx >= len(ld_paths):
        sys.exit(f"image id {idx} but only {len(ld_paths)} ld files under {dataroot}: wrong sample_dataroot?")
    ld = ld_paths[idx]
    a_pt, a_gt = np.asarray(load(pt)), np.asarray(load(gt))
    a_fd = np.asarray(load(ld[:-len("ld.png")] + "fd.png", resize=True))
    rows.append(dict(ckpt=ckpt, id=idx, case=os.path.basename(ld).split("_")[0],
                     slice=os.path.basename(ld)[:-len("_ld.png")],
                     psnr=round(psnr(a_pt, a_gt), 4), ssim=round(ssim(a_gt, a_pt, data_range=255), 4),
                     gt_matches_fd=int(np.abs(a_gt.astype(int) - a_fd).max() <= 1),
                     ld=ld, pt=pt, gt=gt))
assert rows, f"no *_pt.png / *_gt.png pairs in {folder}"

bad = sum(1 - r["gt_matches_fd"] for r in rows)
if bad:
    print(f"WARNING: {bad}/{len(rows)} ground truths do not match their full-dose file; "
          "the low-dose inputs are probably paired wrongly (check sample_dataroot)")

# n/4 worst + n/4 best + the rest spread evenly over the test-set order
by_psnr = sorted(rows, key=lambda r: r["psnr"])
k = n_keep // 4
keep = {r["id"] for r in by_psnr[:k] + by_psnr[len(by_psnr) - k:]}
rest = [r for r in rows if r["id"] not in keep]
need = min(n_keep - len(keep), len(rest))
if need > 0:
    keep.update(rest[j]["id"] for j in np.linspace(0, len(rest) - 1, need).round().astype(int))

with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for r in rows:
        r["in_zip"] = int(r["id"] in keep)
        if r["in_zip"]:
            base = f"{r['ckpt']}_{r['id']}"
            buf = io.BytesIO(); load(r["ld"], resize=True).save(buf, "PNG")   # the input as the model saw it
            z.writestr(f"{base}_ld.png", buf.getvalue())
            z.write(r["pt"], f"{base}_pt.png")
            z.write(r["gt"], f"{base}_gt.png")
    s = io.StringIO()
    fields = ["ckpt", "id", "case", "slice", "psnr", "ssim", "gt_matches_fd", "in_zip"]
    w = csv.DictWriter(s, fieldnames=fields, extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
    z.writestr("manifest.csv", s.getvalue())

ps = np.array([r["psnr"] for r in rows])
print(f"{out}: {len(rows)} images scored (PSNR mean {ps.mean():.2f} dB), {len(keep)} kept as ld/pt/gt triples")
