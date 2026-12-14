#!/usr/bin/env python3
"""Compare the training loss of two runs, step for step.

Usage: python compare_loss.py <baseline stdout.txt> <ddp stdout.txt> [out.png]

It prints the AVERAGE loss over ten equal blocks of steps, up to the last step both logs have, and
saves a plot of a moving average if matplotlib is installed.

Averages, not single steps: a batch with an image at time step 0 gives a much larger loss. With DDP
the log holds rank 0's share of each batch only (8 of 16 images on 2 GPUs), so it is noisier.
If a run was resumed, its log repeats some step numbers; the last occurrence is kept.
"""
import os
import re
import sys


def read(path):
    by_step = {}
    with open(os.path.expanduser(path)) as f:
        for line in f:
            m = re.search(r"step: (\d+), loss: ([0-9.eE+-]+)", line)
            if m:
                by_step[int(m.group(1))] = float(m.group(2))
    return by_step


def mean(values):
    return sum(values) / len(values)


def main():
    base, ddp = read(sys.argv[1]), read(sys.argv[2])
    if not base or not ddp:
        sys.exit("no loss lines found in one of the logs")
    last = min(max(base), max(ddp))
    block = max(1, last // 10)

    print(f"{'steps':>17} {'baseline':>10} {'DDP':>10} {'DDP/baseline':>13}")
    for start in range(1, last + 1, block):
        end = min(start + block - 1, last)
        a = [base[s] for s in range(start, end + 1) if s in base]
        b = [ddp[s] for s in range(start, end + 1) if s in ddp]
        if a and b:
            print(f"{start:>7} - {end:<7} {mean(a):>10.0f} {mean(b):>10.0f} {mean(b) / mean(a):>13.2f}")

    if len(sys.argv) < 4:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib is not installed, so no plot)")
        return
    window = max(1, last // 50)
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, run, color in (("1 GPU baseline", base, "#1f5fbf"), ("DDP, 2 GPUs", ddp, "#d9480f")):
        steps = [s for s in sorted(run) if s <= last]
        xs, ys, total = [], [], 0.0
        for i, s in enumerate(steps):
            total += run[s]
            if i >= window:
                total -= run[steps[i - window]]
            if i >= window - 1:
                xs.append(s)
                ys.append(total / window)
        ax.plot(xs, ys, color=color, lw=1.5, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel(f"loss, moving average over {window} steps")
    ax.legend()
    fig.tight_layout()
    fig.savefig(sys.argv[3], dpi=130)
    print("wrote", sys.argv[3])


if __name__ == "__main__":
    main()
