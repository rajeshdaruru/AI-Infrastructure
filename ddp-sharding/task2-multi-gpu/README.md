# Task 2: Run a real multi-GPU training job

**Goal:** run the Task 1 script on two real GPUs and measure how much faster two GPUs are than one.

The key number is **scaling efficiency** = 2-GPU throughput ÷ (2 × 1-GPU throughput). Above 90% is good on one machine.

## Steps

1. Start a RunPod pod: 2× RTX 4090, PyTorch 2.x image, 50 GB volume. Clone this repo and download CIFAR-10 once to the volume.
2. Check the hardware before training:
   ```bash
   nvidia-smi                 # two GPUs, driver version, CUDA version
   nvidia-smi topo -m         # how the GPUs are connected
   python -c "import torch; print(torch.cuda.device_count(), torch.distributed.is_nccl_available())"   # 2 True
   ```
   On 4090s, `topo -m` should show PHB/NODE/SYS (through PCIe and the CPU), not NV# (NVLink). Save the output for Task 4.
3. Measure the raw link speed with [nccl-tests](https://github.com/NVIDIA/nccl-tests):
   ```bash
   git clone https://github.com/NVIDIA/nccl-tests && cd nccl-tests && make
   ./build/all_reduce_perf -b 8 -e 1G -f 2 -g 2
   ```
   Record the bus bandwidth (`busbw`) at 1 GB. This is the ceiling for every gradient sync.
4. Baseline on one GPU, logging images/sec, peak memory (`torch.cuda.max_memory_allocated()`) and epoch time:
   ```bash
   torchrun --standalone --nproc_per_node=1 ../task1-ddp-tutorial/train_ddp.py --backend nccl
   ```
5. Two GPUs. In the log, find the line that says which transport NCCL picked (e.g. `via SHM` or `via P2P`):
   ```bash
   NCCL_DEBUG=INFO torchrun --standalone --nproc_per_node=2 ../task1-ddp-tutorial/train_ddp.py --backend nccl
   ```
   Keep `watch -n 1 nvidia-smi` open in a second terminal. Both GPUs should sit at about the same utilization. If one is idle part of the time, raise `num_workers`.
6. Try two variations and log each: per-GPU batch 64 vs 256 (bigger batches mean fewer syncs per image), and `bucket_cap_mb` 5 vs 25 vs 100.
7. Fill in the results below and write why scaling isn't a perfect 2×.
8. Reload the checkpoint on a single GPU to confirm it works.
9. **Stop the pod.**

Optional (links to the Orchestration topic): wrap the same training function in Ray Train's `TorchTrainer` with `ScalingConfig(num_workers=2, use_gpu=True)` and compare. Ray sets up the process group for you; everything else stays the same.

**Done when** the 2-GPU run completes, the table is filled, and the checkpoint reloads on a single GPU.

## Hardware

- GPUs / driver / CUDA: 2× NVIDIA GeForce RTX 4090 (24 GB each, 450 W power cap), driver 595.112.07, CUDA 13.2
- `nvidia-smi topo -m` connection between GPU0 and GPU1: **`NODE`**, meaning PCIe through two different host bridges inside the same CPU; no NVLink. Both GPUs are on NUMA node 0, with CPU cores 0–63.
- NCCL transport picked: **`SHM/direct/direct`** on all 4 channels, both directions (0→1 and 1→0). GPU-to-GPU traffic goes through shared CPU memory, not direct P2P copies over PCIe.
- NCCL all-reduce bus bandwidth at 1 GB: **3.41 GB/s** (out-of-place). It levels off at about 3.4–3.6 GB/s from 4 MB upward, so ~3.5 GB/s is this link's ceiling.

## Results

Commands used for each row (run on the pod; the bucket rows need the `--bucket-cap-mb` option in `train_ddp.py`):

```bash
# Baseline (1 GPU, batch 128)
torchrun --standalone --nproc_per_node=1 /workspace/task2-multi-gpu/train_ddp.py --backend nccl --data-dir /workspace/data --subset 0 --workers 8 --epochs 3

# DDP (2 GPUs, batch 128)
torchrun --standalone --nproc_per_node=2 /workspace/task2-multi-gpu/train_ddp.py --backend nccl --data-dir /workspace/data --subset 0 --workers 8 --epochs 3

# DDP, small batch (64 per GPU)
torchrun --standalone --nproc_per_node=2 /workspace/task2-multi-gpu/train_ddp.py --backend nccl --data-dir /workspace/data --subset 0 --workers 8 --epochs 3 --batch-size 64

# DDP, large batch (256 per GPU)
torchrun --standalone --nproc_per_node=2 /workspace/task2-multi-gpu/train_ddp.py --backend nccl --data-dir /workspace/data --subset 0 --workers 8 --epochs 3 --batch-size 256

# Baseline, large batch (1 GPU, batch 256)
torchrun --standalone --nproc_per_node=1 /workspace/task2-multi-gpu/train_ddp.py --backend nccl --data-dir /workspace/data --subset 0 --workers 8 --epochs 3 --batch-size 256

# DDP, small buckets (5 MB)
torchrun --standalone --nproc_per_node=2 /workspace/task2-multi-gpu/train_ddp.py --backend nccl --data-dir /workspace/data --subset 0 --workers 8 --epochs 3 --bucket-cap-mb 5

# DDP, large buckets (100 MB)
torchrun --standalone --nproc_per_node=2 /workspace/task2-multi-gpu/train_ddp.py --backend nccl --data-dir /workspace/data --subset 0 --workers 8 --epochs 3 --bucket-cap-mb 100
```

All runs: full CIFAR-10 (50,000 images), `--workers 8`, epoch 2 numbers (epoch 0 includes warm-up). 2-GPU images/sec = rank 0 + rank 1. Scaling efficiency = 2-GPU images/sec ÷ (2 × 1-GPU images/sec). Memory and utilization read from `nvidia-smi`.

| Run | GPUs | Per-GPU batch | `bucket_cap_mb` | Images/sec | Scaling efficiency | Peak memory per GPU (MiB) | GPU util (%) |
|-----|------|---------------|-----------------|------------|--------------------|---------------------------|--------------|
| Baseline | 1 | 128 | 25 | 5,521 | — | 2,096 | 62 |
| DDP | 2 | 128 | 25 | 7,677 (3,842 + 3,835) | 69.5% | 1,778 | 89 |
| DDP, small batch | 2 | 64 | 25 | 4,235 (2,118 + 2,117) | 38.4% (vs batch-128 baseline) | 1,268 | 87 |
| Baseline, large batch | 1 | 256 | 25 | 7,919 | — | 2,790 | 96 |
| DDP, large batch | 2 | 256 | 25 | 11,014 (5,515 + 5,499) | **69.5%** vs batch-256 baseline (99.7% vs batch-128 baseline) | 2,490 | 98 |
| DDP, small buckets | 2 | 128 | 5 | 7,623 (3,815 + 3,808) | 69.0% | 1,778 | 95 |
| DDP, large buckets | 2 | 128 | 100 | 7,522 (3,762 + 3,760) | 68.1% | 1,778 | 100 |

**Checkpoint reload:** ✅ `ckpt.pt` from the 2-GPU run loads into a plain `build_model()` on a single GPU (122 tensors, no `module.` prefix).

## Why scaling isn't a perfect 2×

Two GPUs reached only ~70% scaling efficiency because every step has to all-reduce ResNet-18's ~45 MB of gradients over a slow link. These 4090s have no NVLink, sit on different PCIe host bridges (`NODE`), and NCCL routes traffic through shared CPU memory (`SHM`) at only ~3.5 GB/s, so each sync costs about 45 MB ÷ 3.5 GB/s ≈ 13 ms. Adding that sync time to the 1-GPU compute time predicts the measured epoch times almost exactly (table below), so communication is essentially the whole 30% overhead. DDP's bucket overlap hides only ~0.5 s per epoch at batch 128, and changing bucket size (5 / 25 / 100 MB) moved throughput by under 2%. A bigger batch makes each GPU faster but doesn't fix the scaling, while a tiny batch (64) makes it much worse (38%) because it doubles the number of syncs per epoch.

| Per-GPU batch | Syncs per epoch (per rank) | Sync time (× 13 ms) | Compute time (25,000 images at 1-GPU speed) | Predicted epoch | Measured epoch |
|---------------|----------------------------|---------------------|---------------------------------------------|-----------------|----------------|
| 128 | 196 | ~2.5 s | 25,000 ÷ 5,521 ≈ 4.5 s | ~7.0 s | 6.5 s |
| 256 | 98 | ~1.3 s | 25,000 ÷ 7,919 ≈ 3.2 s | ~4.5 s | 4.5 s |

What would close the gap: GPUs with NVLink or working P2P (a much faster link), larger models or batches that do more compute per sync, or gradient compression to send fewer bytes.
