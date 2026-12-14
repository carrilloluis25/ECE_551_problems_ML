# Did a DDP run save and resume correctly? Only reads the run folder. Used by slurm/ddp_train_check.sh.
# Usage: python check_ddp_checkpoint.py <run folder> <first stop step> <final step>
import math, os, re, sys
import torch

run, first, second = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
failed = []


def check(what, passed, detail=""):
    print(f"  {'PASS' if passed else 'FAIL'}  {what}" + (f"  ({detail})" if detail else ""))
    if not passed:
        failed.append(what)


rows = re.findall(r"step: (\d+), loss: (\S+)", open(os.path.join(run, "stdout.txt")).read())
steps = [int(s) for s, _ in rows]
check(f"log has steps 1 to {second}, once each and in order", steps == list(range(1, second + 1)),
      f"{len(steps)} step lines")
check("every logged loss is a finite number", all(math.isfinite(float(v)) for _, v in rows))

weights = {}
for n in (first, second):
    path = os.path.join(run, f"ckpt_{n}.pth")
    if not os.path.exists(path):
        check(f"ckpt_{n}.pth exists", False)
        continue
    state = torch.load(path, map_location="cpu", weights_only=False)
    model, optimizer, step, ema = state[0], state[1], state[3], state[4]
    updates = sorted({int(v["step"]) for v in optimizer["state"].values()})
    check(f"ckpt_{n}: saved step is {n}", step == n, f"saved {step}")
    # if resuming had lost the optimizer's state, the second file would count only the new updates
    check(f"ckpt_{n}: optimizer has made {n} updates", updates == [n], f"found {updates[:3]}")
    check(f"ckpt_{n}: model names start with 'module.'", all(k.startswith("module.") for k in model))
    check(f"ckpt_{n}: EMA names have no 'module.'", not any(k.startswith("module.") for k in ema))
    check(f"ckpt_{n}: all weights and EMA values are finite",
          all(bool(torch.isfinite(v).all()) for d in (model, ema) for v in d.values()))
    weights[n] = model

if len(weights) == 2:
    check("weights changed after resuming",
          any(not torch.equal(weights[first][k], weights[second][k]) for k in weights[first]))
latest = os.path.basename(os.path.realpath(os.path.join(run, "ckpt.pth")))
check(f"ckpt.pth points to ckpt_{second}.pth", latest == f"ckpt_{second}.pth", latest)

print("OVERALL:", "PASS" if not failed else "CHECK")
sys.exit(1 if failed else 0)
