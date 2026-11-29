# Task 1: Work through a PyTorch DDP tutorial

**Goal:** write a DDP training script from memory and explain every line. It runs on the laptop's CPU with the `gloo` backend, so it costs nothing. The same script runs on GPUs in Task 2 by changing one argument (`--backend nccl`).

## Materials (in this order)

1. [PyTorch DDP video series](https://docs.pytorch.org/tutorials/beginner/ddp_series_intro.html), about 1 hour: single GPU → multi-GPU → torchrun → multi-node.
2. [Getting Started with Distributed Data Parallel](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html), the written reference. Read it after the videos.
3. [DDP API docs](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html), only for the parameters you use.

## Concepts to be able to explain

| Concept | What it means | Where it shows up in code |
|---------|---------------|---------------------------|
| Process group | The set of processes that talk to each other; one process per GPU | `dist.init_process_group(backend)` |
| Rank / local rank / world size | Global process id / GPU index on this machine / total processes | `RANK`, `LOCAL_RANK`, `WORLD_SIZE` env vars set by `torchrun` |
| Backend | The library that moves tensors: `nccl` for GPUs, `gloo` for CPU | `init_process_group("nccl")` |
| Model replica | Every GPU holds a full copy of the model, weights kept identical | `DDP(model, device_ids=[local_rank])` |
| Data sharding | Each rank sees a different slice of the dataset each epoch | `DistributedSampler` + `sampler.set_epoch(epoch)` |
| Gradient all-reduce | After backward, gradients are averaged across all ranks so every replica takes the same step | Automatic inside `loss.backward()` |
| Bucketing + overlap | Gradients are grouped into ~25 MB buckets and sent while backward is still running | `bucket_cap_mb` argument |
| Effective batch size | Per-GPU batch × world size; learning rate often scales with it | Your config |

## Steps

1. Create a Python 3.11 venv and `pip install torch torchvision`.
2. Watch videos 1–3. Pause and type the code yourself; don't copy-paste.
3. Write `train_ddp.py` in this folder: ResNet-18 on CIFAR-10, with a `--backend` argument (`gloo` default, `nccl` for Task 2). You can reuse `build_model()` from [../../cifar10-gpu-training/train.py](../../cifar10-gpu-training/train.py).
4. Run it on CPU with two processes and a 2,000-image subset, so an epoch takes about a minute:
   ```bash
   torchrun --standalone --nproc_per_node=2 train_ddp.py
   ```
5. **Prove the replicas stay in sync:** after one step, print the sum of the first layer's weights on each rank. The numbers must match exactly.
6. **Prove the data is split:** print the first 5 sample indices each rank sees. They must differ. Then remove `set_epoch` and watch the order repeat every epoch.
7. **Break it on purpose**, once each:
   - Drop `DistributedSampler`: both ranks train on identical data.
   - Save from every rank: two processes write the same file.
8. Answer the two questions below in your own words.

**Done when** the script runs on CPU with 2 processes, the weight sums match across ranks, and both questions are answered.

## Observations

| Check | Rank 0 | Rank 1 |
|-------|--------|--------|
| First-layer weight sum after 1 step | 1.067768 | 1.067768 |
| First 5 sample indices, epoch 0 | [44, 1723, 1039, 1321, 1065] | [1, 1073, 1589, 1453, 1997] |
| First 5 sample indices, epoch 1 | [1845, 992, 251, 1739, 1135] | [649, 351, 1488, 1054, 42] |
| First 5 indices, epoch 1, without `set_epoch` | [44, 1723, 1039, 1321, 1065] | [1, 1073, 1589, 1453, 1997] |

What happened without `DistributedSampler`: each rank ran **16 steps per epoch instead of 8**, because each one shuffled and trained on all 2,000 images instead of its own 1,000. The epoch took **94.3 s instead of ~50 s** at the same 21 img/s per rank, so over the epoch both ranks saw every image: double the work for no extra learning. The conv1 weight sums still matched (`10.535553` on both), because DDP still averages gradients. Nothing errors out, which is what makes this bug easy to miss.

What happened when every rank saved: both ranks printed `saved ckpt.pt`, writing the same 45 MB file **8 ms apart** (rank 0 at `...246.936`, rank 1 at `...246.944`). This time the file loaded fine (122 tensors, no `module.` prefix), but only because the two copies were identical and the writes happened not to overlap. With slower storage or bigger checkpoints the writes can interleave and corrupt the file, and on N GPUs it's N copies of the disk I/O for one useful file.

## Questions

**What happens between `loss.backward()` and `opt.step()`?**

Each rank computes gradients on its own slice of the batch (rank 0 and rank 1 saw different images, e.g. indices `[44, 1723, ...]` vs `[1, 1073, ...]`), so at first their gradients differ. Inside `loss.backward()`, DDP all-reduces them: as each ~25 MB bucket of gradients is ready, it is averaged across ranks while the rest of the backward pass keeps running. `backward()` only returns once that averaging is done, which is why both ranks always finished each epoch at the same time (49.9 s / 50.8 s). `opt.step()` then runs locally with no communication, and because every rank applies the same averaged gradient to the same weights, the replicas stay identical: both ranks printed the same conv1 weight sum after step 1 (`1.067768` in one run, `-8.466669` in another).

**Why does only rank 0 save the checkpoint?**

After every step all ranks hold identical weights, so one copy is enough; saving from every rank repeats the same work N times. Worse, all ranks would write the same file at the same moment, which can leave it corrupted or half-written.
