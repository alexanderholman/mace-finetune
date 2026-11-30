"""Make tiny smoke-test subsets: the smallest cells from train/val.

Smoke test only — proves the fine-tune command, data format and
foundation loading work end-to-end without running a real fine-tune.
"""
from ase.io import read, write

base = "/home/hatch/workspace/mace-test/dataset_clean"
train = read(f"{base}/train.xyz", index=":")
val = read(f"{base}/val.xyz", index=":")
train_sorted = sorted(train, key=len)
val_sorted = sorted(val, key=len)
smoke_train = train_sorted[:12]
smoke_val = val_sorted[:4]
write("/home/hatch/workspace/mace-test/finetune/smoke_train.xyz", smoke_train)
write("/home/hatch/workspace/mace-test/finetune/smoke_val.xyz", smoke_val)
print("smoke_train:", len(smoke_train), "frames, natoms:",
      [len(a) for a in smoke_train])
print("smoke_val:", len(smoke_val), "frames, natoms:",
      [len(a) for a in smoke_val])
