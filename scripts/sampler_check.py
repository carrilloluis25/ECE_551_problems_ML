# Step 3: how does DistributedSampler split 13,211 images over 2 ranks? No GPU needed.
from collections import Counter
from torch.utils.data import DistributedSampler

N = 13211
data = range(N)                      # the sampler only needs to know how many items there are

def make(rank, drop_last=False):
    return DistributedSampler(data, num_replicas=2, rank=rank, shuffle=True, seed=0, drop_last=drop_last)

for drop_last in (False, True):
    r0, r1 = list(make(0, drop_last)), list(make(1, drop_last))
    count = Counter(r0 + r1)
    twice = [i for i, c in count.items() if c > 1]
    print(f"drop_last={drop_last}: rank 0 gets {len(r0)}, rank 1 gets {len(r1)} | "
          f"images used twice: {len(twice)} | images left out: {N - len(count)}")
    for i in twice:
        print(f"   image {i}: in rank 0: {i in r0}, in rank 1: {i in r1}")

s = make(0)                          # one sampler, reused each epoch, as in a training loop
first, second = list(s), list(s)
print("WITHOUT set_epoch: epoch 2 has the same order as epoch 1:", first == second)

s.set_epoch(0); first = list(s)
s.set_epoch(1); second = list(s)
print("WITH set_epoch   : epoch 2 has the same order as epoch 1:", first == second)
print(f"WITH set_epoch   : rank 0 images it had in both epochs: {len(set(first) & set(second))} of {len(first)}")
