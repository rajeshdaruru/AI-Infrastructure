# Task 3: Study sharding (ZeRO paper + FSDP2)

**Goal:** explain why DDP runs out of memory, how sharding fixes it and what it costs in network traffic, then prove it on the pod. DDP keeps a full copy of everything on every GPU; sharding splits it so each GPU holds only 1/N.

## Reading plan

1. [ZeRO paper](https://arxiv.org/abs/1910.02054) (Rajbhandari et al., 2019): read Section 3 (where the memory goes), Section 5 (the three ZeRO-DP stages) and Section 7 (communication cost). Skim the rest; skip ZeRO-R on a first pass.
2. [Getting Started with FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html): PyTorch's own version of ZeRO stage 3, built on `fully_shard` and DTensor.
3. [fully_shard API docs](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html), for `reshard_after_forward` and `MixedPrecisionPolicy`.

## The memory math

With mixed-precision Adam, each parameter costs **16 bytes**: 2 for the half-precision weight, 2 for its gradient and 12 for optimizer state (fp32 weight copy, momentum, variance). Activations come on top. For Ψ parameters on N GPUs:

| Approach | What is split across GPUs | Model-state memory per GPU | 1.7B model on 2 GPUs | Traffic per step vs DDP |
|----------|---------------------------|----------------------------|----------------------|-------------------------|
| DDP | Nothing | 16Ψ | 27.2 GB (doesn't fit a 24 GB 4090) | 1× (all-reduce) |
| ZeRO-1 | Optimizer state | 4Ψ + 12Ψ/N | 17.0 GB | 1× |
| ZeRO-2 | + gradients | 2Ψ + 14Ψ/N | 15.3 GB | 1× |
| ZeRO-3 / FSDP2 | + weights | 16Ψ/N | 13.6 GB | 1.5× |

Key insight from Section 7: stages 1 and 2 save memory for free, because an all-reduce is already a reduce-scatter plus an all-gather. Stage 3 adds one extra all-gather of the weights in the backward pass, so it costs 1.5× the traffic.

## How FSDP2 runs one training step

1. Each GPU stores only its 1/N slice of every layer.
2. **Forward:** just before a layer runs, all-gather its full weights, compute, then free the parts that aren't yours (`reshard_after_forward=True`).
3. **Backward:** all-gather the layer's weights again, compute gradients, then reduce-scatter so each GPU keeps only its slice of the averaged gradient.
4. **Optimizer step:** each GPU updates only its own slice. No communication.
5. Prefetching overlaps the next layer's all-gather with the current layer's compute, the same trick DDP uses with buckets.

## Hands-on steps (on the 2× 4090 pod)

1. Run the tutorial's own `train.py` unchanged: `torchrun --nproc_per_node 2 train.py`, then again with `--mixed-precision`.
2. Switch to a real model: Qwen3-0.6B with Hugging Face `transformers`, sequence length 512, AdamW, a small text dataset.
3. Run it with DDP and record peak memory per GPU.
4. Run it with FSDP2: call `fully_shard(layer, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))` on each decoder layer in `model.model.layers`, then `fully_shard(model)` on the root. Record peak memory and step time.
5. Scale up to Qwen3-1.7B. DDP should fail with CUDA out of memory, matching the table. FSDP2 should fit; turn on activation checkpointing if it doesn't.
6. Run FSDP2 once with `reshard_after_forward=False` (behaves like ZeRO-2). Memory goes up, speed goes up: the tradeoff in one switch.
7. Save a checkpoint with `torch.distributed.checkpoint` and reload it.
8. **Stop the pod.**

**Done when** you can derive the memory table on a whiteboard and your measured results roughly match it (activations explain the gap).

## Results

| Model | Method | Peak memory per GPU (GB) | Step time (s) | Notes |
|-------|--------|--------------------------|---------------|-------|
| Qwen3-0.6B | DDP | | | |
| Qwen3-0.6B | FSDP2 | | | |
| Qwen3-1.7B | DDP | | | Expect OOM |
| Qwen3-1.7B | FSDP2 | | | |
| Qwen3-1.7B | FSDP2, `reshard_after_forward=False` | | | |

## Gap between predicted and measured memory

_TODO_
