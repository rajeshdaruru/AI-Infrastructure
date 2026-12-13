
import argparse
import os
import time

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, DistributedSampler, Subset

# TODO(DDP): import torch.distributed (as dist), DistributedDataParallel (as DDP)
#            and DistributedSampler.

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def build_model(num_classes: int = 10) -> nn.Module:
    """ResNet-18 for 32x32 images (same as cifar10-gpu-training/train.py)."""
    model = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def get_dataset(data_dir: str, subset: int):
    tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    ds = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=tf)
    return Subset(ds, range(subset)) if subset else ds


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="gloo", choices=["gloo", "nccl"], help="gloo = CPU, nccl = GPU")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128, help="per process (per GPU)")
    p.add_argument("--lr", type=float, default=0.1, help="base LR for one process")
    p.add_argument("--subset", type=int, default=2000, help="train on N images; 0 = all 50,000")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--out", default="ckpt.pt")
    p.add_argument("--bucket-cap-mb", type=int, default=25, help="DDP gradient bucket size in MB")

    return p.parse_args()


def main():
    args = parse_args()

    # ---------------------------------------------------------------- setup
    # TODO(DDP): start the process group with args.backend.
    dist.init_process_group(args.backend)
    # TODO(DDP): read RANK, LOCAL_RANK and WORLD_SIZE from the environment (torchrun sets them).
    # rank, local_rank, world_size = 0, 0, 1          # placeholders for a single process
    rank = int(os.environ["RANK"])               # my id across all machines
    local_rank = int(os.environ["LOCAL_RANK"])   # my GPU index on this machine (used with nccl)
    world_size = int(os.environ["WORLD_SIZE"])   # how many processes in total

    # TODO(DDP): with nccl, use cuda:<local_rank> and call torch.cuda.set_device on it.
    if args.backend == "nccl":
        device = torch.device(f"cuda:{local_rank}")   # rank 0 → cuda:0, rank 1 → cuda:1
        torch.cuda.set_device(device)                 # make this the default GPU for this process
    else:
        device = torch.device("cpu")                  # gloo on the laptop still works


    # ----------------------------------------------------------------- data
    # Every process calls this. Think about it: what goes wrong if 2 ranks download at once?
    # TODO(DDP, optional): let rank 0 download first, and make the others wait (a barrier).
    # train_set = get_dataset(args.data_dir, args.subset)
    if rank == 0:
        train_set = get_dataset(args.data_dir, args.subset)   # rank 0 downloads
    dist.barrier()                                            # others wait here
    if rank != 0:
        train_set = get_dataset(args.data_dir, args.subset)   # files exist now, just read them


    # TODO(DDP): create a DistributedSampler so each rank gets a different slice.
    # sampler = None
    sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=(sampler is None),       # a sampler does its own shuffling
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=(args.backend == "nccl"),
    )

    # ---------------------------------------------------------------- model
    model = build_model().to(device)
    # TODO(DDP): wrap the model in DDP (device_ids only for nccl).
    if args.backend == "nccl":
        model = DDP(model, device_ids=[local_rank], bucket_cap_mb=args.bucket_cap_mb)
    else:
        model = DDP(model)



    # Effective batch = per-process batch x world_size, so the LR is scaled with it.
    opt = torch.optim.SGD(model.parameters(), lr=args.lr * world_size, momentum=0.9, weight_decay=5e-4)
    loss_fn = nn.CrossEntropyLoss()

    if rank == 0:
        print(f"backend={args.backend} world_size={world_size} device={device} "
              f"images={len(train_set)} effective_batch={args.batch_size * world_size}")

    # ---------------------------------------------------------------- train
    for epoch in range(args.epochs):
        # TODO(DDP): tell the sampler which epoch it is (try removing this later and see what repeats).
        sampler.set_epoch(epoch)

        # CHECK 2 (data is split): print the first 5 sample indices this rank will see.
        # TODO(DDP): print(f"[rank {rank}] epoch {epoch} first indices: {list(sampler)[:5]}")
        print(f"[rank {rank}] epoch {epoch} first indices: {list(sampler)[:5]}")

        model.train()
        t0 = time.time()
        total_loss, seen = 0.0, 0
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()      # under DDP, what happens to the gradients here?
            opt.step()

            total_loss += loss.item() * y.size(0)
            seen += y.size(0)

            # CHECK 1 (replicas in sync): after the very first step, every rank must print the same number.
            if epoch == 0 and step == 0:
                first_layer = model.module.conv1    # TODO(DDP): once wrapped, the real model is model.module
                print(f"[rank {rank}] conv1 weight sum after step 1: {first_layer.weight.sum().item():.6f}")

        elapsed = time.time() - t0
        print(f"[rank {rank}] epoch {epoch}  loss {total_loss / seen:.4f}  "
              f"{seen / elapsed:.0f} img/s on this rank  ({elapsed:.1f}s)")

    # ----------------------------------------------------------------- save
    # TODO(DDP): only rank 0 should save, and it should save the unwrapped model (model.module).
    if rank == 0:
        torch.save(model.module.state_dict(), args.out)
        print(f"[rank {rank}] saved {args.out}")


    # TODO(DDP): shut down the process group.
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
