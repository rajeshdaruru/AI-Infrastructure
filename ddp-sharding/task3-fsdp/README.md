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

The table uses Ψ = 1.7 billion and decimal GB. The script prints GiB for the real 1.72B parameters, so it predicts 25.6 GB for DDP and 12.8 GB for FSDP2. These are the same amounts in different units.

## How FSDP2 runs one training step

1. Each GPU stores only its 1/N slice of every layer.
2. **Forward:** just before a layer runs, all-gather its full weights, compute, then free the parts that aren't yours (`reshard_after_forward=True`).
3. **Backward:** all-gather the layer's weights again, compute gradients, then reduce-scatter so each GPU keeps only its slice of the averaged gradient.
4. **Optimizer step:** each GPU updates only its own slice. No communication.
5. Prefetching overlaps the next layer's all-gather with the current layer's compute, the same trick DDP uses with buckets.

## Hands-on steps (on the 2× 4090 pod)

1. Run the tutorial's own script unchanged: `torchrun --nproc_per_node 2 example.py`, then again with `--mixed-precision`. This is PyTorch's official FSDP2 example (`pytorch/examples`, `distributed/FSDP2/example.py`; there is no `train.py`), not your own script. It checks that FSDP2, NCCL and the GPUs work before you touch any FSDP code. If it fails, the problem is the pod setup, not your code.
   - **What it does:** builds a small Transformer and trains it on random tokens, so nothing needs downloading. It calls `fully_shard()` on each layer and then on the whole model, so each GPU holds half the weights. It trains for a few steps and saves a checkpoint.
   - **`--mixed-precision`:** adds `MixedPrecisionPolicy(param_dtype=bfloat16, reduce_dtype=float32)`, the same setting `train_qwen.py` uses later.

   ```bash
   cd /workspace
   git clone https://github.com/pytorch/examples.git
   cd examples/distributed/FSDP2
   pip install -r requirements.txt

   torchrun --nproc_per_node 2 example.py                     # run 1: fp32
   rm -rf checkpoints                                         # otherwise run 2 resumes from run 1's checkpoint
   torchrun --nproc_per_node 2 example.py --mixed-precision   # run 2: bf16 compute
   ```
   The first run creates a `checkpoints/` folder. A later run loads from it if it exists, so delete it between runs for a clean comparison.
   Keep `watch -n 1 nvidia-smi` open in a second terminal. Note the memory and speed of each run: the bf16 run should be faster and use less memory. Read through `example.py` and find where `fully_shard` and `MixedPrecisionPolicy` are called; `train_qwen.py` follows the same pattern.

   Done when both runs finish without errors. If a run hangs at the first step: `export NCCL_P2P_DISABLE=1`, then run again.
2. Switch to a real model: Qwen3-0.6B with Hugging Face `transformers`, sequence length 512, AdamW, a small text dataset. [train_qwen.py](train_qwen.py) already does all of this:
   - **Model:** `--model Qwen/Qwen3-0.6B` (the default), loaded in fp32 with `AutoModelForCausalLM.from_pretrained(...)`.
   - **Sequence length:** `--seq-len 512` (the default). The text is cut into 512-token blocks.
   - **Optimizer:** `torch.optim.AdamW(model.parameters(), lr=1e-5)`.
   - **Dataset:** wikitext-2 (~2M tokens) from Hugging Face `datasets`, tokenized with Qwen's tokenizer. `DistributedSampler` gives each GPU different blocks.

   Copy the script to the pod and do a short run:
   ```bash
   # On the Mac
   scp -P <PORT> -i ~/.ssh/id_ed25519 ddp-sharding/task3-fsdp/train_qwen.py root@<POD_IP>:/workspace/task3-fsdp/

   # On the pod
   pip install "transformers>=4.51" datasets
   export HF_HOME=/workspace/hf          # model and dataset cache go on the 50 GB volume
   cd /workspace/task3-fsdp
   torchrun --standalone --nproc_per_node=2 train_qwen.py --mode ddp --model Qwen/Qwen3-0.6B --steps 10
   ```
   The first run downloads the model (~1.2 GB) and wikitext-2 (~10 MB). It worked if:
   - **`params` is about 0.60B:** the real model loaded.
   - **The loss starts around 2–4 and goes down:** it's already a trained language model. A starting loss around 12 (≈ ln of the 151k-token vocabulary) means the weights didn't load.

   If it fails:
   - `KeyError: 'qwen3'`: upgrade with `pip install -U "transformers>=4.51"`.
   - The dataset download fails: add `--data random`. Memory and speed are the same, but the loss means nothing.
   - It hangs at the first step: `export NCCL_P2P_DISABLE=1`.
3. Run it with DDP and record peak memory per GPU.
4. Run it with FSDP2: call `fully_shard(layer, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))` on each decoder layer in `model.model.layers`, then `fully_shard(model)` on the root. Record peak memory and step time.
5. Scale up to Qwen3-1.7B. DDP should fail with CUDA out of memory, matching the table. FSDP2 should fit; turn on activation checkpointing if it doesn't.
6. Run FSDP2 once with `reshard_after_forward=False` (behaves like ZeRO-2). Memory goes up, speed goes up: the tradeoff in one switch.
7. Save a checkpoint with `torch.distributed.checkpoint` and reload it.
8. **Stop the pod.**

Steps 2–7 use [train_qwen.py](train_qwen.py). It needs `pip install "transformers>=4.51" datasets`. These are the commands behind each row of the results table:

```bash
torchrun --standalone --nproc_per_node=2 train_qwen.py --mode ddp  --model Qwen/Qwen3-0.6B --steps 10            # step 3
torchrun --standalone --nproc_per_node=2 train_qwen.py --mode fsdp --model Qwen/Qwen3-0.6B                       # step 4
torchrun --standalone --nproc_per_node=2 train_qwen.py --mode ddp  --model Qwen/Qwen3-1.7B                       # step 5: OOM
torchrun --standalone --nproc_per_node=2 train_qwen.py --mode fsdp --model Qwen/Qwen3-1.7B                       # step 5: fits
torchrun --standalone --nproc_per_node=2 train_qwen.py --mode fsdp --model Qwen/Qwen3-1.7B --ac                  # step 5, activation checkpointing
torchrun --standalone --nproc_per_node=2 train_qwen.py --mode fsdp --model Qwen/Qwen3-1.7B --no-reshard          # step 6
torchrun --standalone --nproc_per_node=2 train_qwen.py --mode fsdp --model Qwen/Qwen3-0.6B --save ckpt_fsdp      # step 7
```

Each run ends with a `RESULT` line per rank: peak memory, step time and tokens/sec. That line goes into the table below.

Problems hit on the pod, already fixed in the script:
- **`Invalid HF URI ... got 'wikitext'`:** newer `huggingface_hub` needs `owner/name` dataset IDs, so the script now loads `Salesforce/wikitext`.
- **`429 Too Many Requests` for `kernels-community/...`:** transformers tried to download optimized kernels from the Hugging Face Hub, and shared pod IPs got rate-limited. The script sets `USE_HUB_KERNELS=0`. For model downloads, set `HF_TOKEN`; once everything is cached, set `HF_HUB_OFFLINE=1`.
- **`gradient_checkpointing_enable` is deprecated:** transformers v5 renamed it, so the script calls `activation_checkpointing_enable` when that exists.

**Done when** you can derive the memory table on a whiteboard and your measured results roughly match it (activations explain the gap).

## Results

**Summary:**
- FSDP2 cut peak memory on Qwen3-0.6B from 17.89 GB to 11.00 GB, a 39% saving, at a cost of 3.5% in step time.
- Qwen3-1.7B ran out of memory under DDP but trained under FSDP2 (19.84 GB).
- On 1.7B, activation checkpointing (`--ac`) saved another 3.8 GB, and turning off resharding (`--no-reshard`) bought 20% more speed for 2.5 GB.
- The measured memory matches the 16-bytes-per-parameter math once activations and DDP's gradient buckets are added.

Hardware: 2× RTX 4090 on a different pod from Task 2. `nvidia-smi topo -m` shows **`PHB`**: both GPUs sit behind the same PCIe host bridge (Task 2's pod showed `NODE`, two bridges), NUMA node 0, CPU cores 0–31. NCCL picked `SHM/direct/direct` on 2 channels, so traffic still goes through CPU memory, with no P2P or NVLink. A DDP step that all-reduces 2.4 GB of fp32 gradients in 0.43 s implies this link is faster than Task 2's 3.4 GB/s.

All runs: 2× RTX 4090, per-GPU batch 4 × 512 tokens, AdamW, fp32 weights with bf16 compute. Memory is `torch.cuda.max_memory_allocated()` in GiB (the script prints it as GB). Step time is the average after the 5 warm-up steps.

| Model | Method | Peak memory per GPU (GB) | Step time (s) | Notes |
|-------|--------|--------------------------|---------------|-------|
| Qwen3-0.6B | DDP | 17.89 (19.68 reserved) | 0.430 | 9,519 tokens/s total. 10-step run. Predicted model state 8.9 GB; 4.44 GB after DDP wrap; loss 3.14 → 3.04 |
| Qwen3-0.6B | FSDP2 | 11.00 (13.29 reserved) | 0.445 | 9,201 tokens/s total. 30-step run. **6.89 GB less than DDP (−39%)**, 3.5% slower. 1.11 GB after load = half the fp32 weights; loss 3.14 → 2.79 |
| Qwen3-1.7B | DDP | **OOM** (22.62 of 23.5 GB before failing) | — | CUDA out of memory at step 0, on both GPUs. Predicted model state 25.6 GB > 23.5 GB of GPU memory. 12.82 GB used just after the DDP wrap |
| Qwen3-1.7B | FSDP2 | 19.84 (22.87 reserved) | 1.324 | 3,093 tokens/s total. 30-step run. **Fits without activation checkpointing**, where DDP ran out of memory. 3.21 GB after load = half the fp32 weights; loss 2.96 → 2.48 |
| Qwen3-1.7B | FSDP2 + activation checkpointing (`--ac`) | 16.04 (21.05 reserved) | 1.238 | 3,309 tokens/s total. 30-step run. **3.8 GB less than without `--ac`, and 6.5% faster** instead of the usual ~30% slower. Same losses (2.96 → 2.48) |
| Qwen3-1.7B | FSDP2, `reshard_after_forward=False` | 22.37 (22.92 reserved) | 1.052 | 3,894 tokens/s total. 30-step run, no `--ac`. **+2.53 GB vs FSDP2 and 20.5% faster** (+26% tokens/s). Just fits: 0.6 GB left. Same losses |

**Checkpoint (step 7):** ✅ Qwen3-0.6B FSDP2 saved with `torch.distributed.checkpoint` to `ckpt_fsdp/`. Each GPU wrote its own shard, with no gather onto one GPU. Loading it back gave `reloaded 311 tensors, match original: True` on both ranks. The same run also repeated the step-4 numbers (11.00 GB peak, 0.446 s vs 0.445 s per step), so the measurements are repeatable.

## Gap between predicted and measured memory

**Qwen3-0.6B, DDP:** predicted 8.9 GB of model state, measured 17.89 GB peak. Where the extra ~9 GB comes from:

| Piece | Size | Where it shows up |
|-------|------|-------------------|
| fp32 weights (4 B/param) | 2.2 GB | |
| DDP gradient buckets: a second fp32 copy of the gradients that DDP allocates when it wraps the model | 2.2 GB | "memory after model load" is 4.44 GB, double the 2.2 GB of weights, before any training step |
| fp32 gradients (4 B/param) | 2.2 GB | |
| AdamW momentum + variance (8 B/param) | 4.5 GB | Allocated on the first `opt.step()`, which is why peak memory rose from 13.44 GB at step 0 to 17.89 GB by step 5 |
| Activations, mostly the logits: 4 × 512 tokens × 151,936 vocab, kept in bf16 and fp32 for the loss | ~6–7 GB | The remainder. Grows with batch × sequence length |

So the 16-bytes-per-parameter rule covers the model state correctly (8.9 GB). DDP's buckets add one more gradient-sized copy, and the large vocabulary makes the activations almost as big as the model state.

**Qwen3-0.6B, FSDP2:** predicted 4.4 GB of model state per GPU, measured 11.00 GB peak.

| Piece | DDP | FSDP2 | Why |
|-------|-----|-------|-----|
| Weights + gradients + AdamW state | 8.9 GB | 4.45 GB | Each GPU keeps only its half (16 B/param ÷ 2) |
| Extra gradient copy | 2.2 GB (buckets) | 0 | FSDP2 reduce-scatters straight into each GPU's own gradient shard |
| After model load | 4.44 GB | 1.11 GB | Half of the 2.2 GB fp32 weights, and no buckets |
| Activations + temporary full layers (the remainder) | ~6.8 GB | ~6.5 GB | Not sharded: each GPU still runs its own 4 × 512 batch through the full model |
| **Peak** | **17.89 GB** | **11.00 GB** | Saved 6.89 GB, close to the predicted 4.45 + 2.2 = 6.7 GB |

FSDP2 shards only the model state, so activations are now the biggest part of memory (~60%). Halving them needs a smaller batch or activation checkpointing (`--ac`), not more sharding.

The cost was only 3.5% in step time (0.445 s vs 0.430 s). The "1.5× traffic" rule counts every transfer at the same precision. Here the weights are gathered in bf16, half the size of DDP's fp32 gradients. Each GPU sends about 2.4 GB per step either way:
- **DDP:** an all-reduce of 2.4 GB of fp32 gradients.
- **FSDP2:** two bf16 weight all-gathers (0.6 GB each), plus a reduce-scatter of the fp32 gradients (1.2 GB).

Equal traffic explains why the step times are almost equal.

**Qwen3-1.7B, DDP: out of memory, as predicted.** With 1.72B parameters, the 16-bytes-per-parameter rule gives 25.6 GB of model state, more than the 4090's 23.5 GB before a single activation is stored. The run failed even earlier than that:

| Piece | Size | Running total |
|-------|------|---------------|
| fp32 weights | 6.4 GB | 6.4 GB |
| DDP gradient buckets | 6.4 GB | 12.8 GB (matches the 12.82 GB measured after the DDP wrap) |
| fp32 gradients + activations during the first backward | 6.4 GB + activations | crossed 23.5 GB → OOM at 22.62 GB |
| AdamW state (never reached) | 12.8 GB | would have been ~38 GB + activations |

So DDP couldn't even finish one backward pass. The AdamW state, the biggest piece, was never allocated.

**Qwen3-1.7B, FSDP2: fits.** Predicted 12.8 GB of model state per GPU, measured 19.84 GB peak.

| Piece | Size |
|-------|------|
| Weights + gradients + AdamW state, half on each GPU | 12.8 GB |
| Activations + temporary full layers (the remainder) | ~7.0 GB, up from ~6.5 GB on 0.6B because the layers are wider |
| **Peak allocated** | **19.84 GB** of 23.5 GB |

It fit without `--ac`, but only just: PyTorch reserved 22.87 GB, about 0.6 GB short of the card's limit. A longer sequence or a batch of 5 would probably run out of memory, and then `--ac` would be needed. Sharding turned a model DDP couldn't train into one that trains on the same two GPUs.

Step time was 1.324 s, 3× the 0.6B run's 0.445 s, for a model 2.9× bigger. Speed scaled with model size, as expected.

**Qwen3-1.7B, FSDP2 + `--ac`:** activation checkpointing keeps only each decoder layer's input during the forward pass and recomputes the rest during backward.
- **Memory:** peak fell from 19.84 GB to 16.04 GB, and reserved memory from 22.87 GB to 21.05 GB, giving back ~2.5 GB of headroom. 16.04 GB is also the step-0 peak of both runs, set while AdamW's state is first allocated. So with `--ac`, the steady-state peak is at most 16.04 GB, and the activations no longer set the maximum.
- **Speed:** recomputing the forward pass usually costs ~20–30% more time. Here the step got *faster* (1.238 s vs 1.324 s). Two likely reasons, not yet tested:
  1. Without `--ac`, memory was almost full (22.87 of 23.5 GB reserved), so PyTorch's allocator probably had to free and re-request memory during steps. With `--ac` it had room.
  2. If each step is mostly waiting on GPU-to-GPU traffic, the extra recompute fits into that waiting time at no cost. Recomputing a layer reuses the weights FSDP2 already gathered for backward, so it adds no traffic.

The losses match the run without `--ac` step for step, so checkpointing changed memory and speed, not the training.

**Qwen3-1.7B, FSDP2 with `reshard_after_forward=False` (ZeRO-2-like): the memory-for-speed tradeoff in one switch.**

| | FSDP2 (default) | `--no-reshard` | Change |
|---|---|---|---|
| Peak allocated | 19.84 GB | 22.37 GB | +2.53 GB |
| Step time | 1.324 s | 1.052 s | −20.5% |
| Tokens/s | 3,093 | 3,894 | +26% |

- **Memory:** after the forward pass, each GPU keeps the full bf16 weights instead of freeing the other half. The full bf16 weights are 3.44 GB. The measured +2.53 GB is a bit less, which fits layers being freed one by one as backward finishes with them.
- **Speed:** backward no longer has to all-gather the weights again. That cuts the data each GPU sends per step from about 6.9 GB to about 5.2 GB, 25% less. Step time fell 20.5%, close to that, which suggests these steps are mostly waiting on the GPU-to-GPU link.
- **This also weakens explanation 1 for the `--ac` speed-up:** this run had even fuller memory (22.92 GB reserved) and was still the fastest. So a nearly full allocator isn't what slows steps down.

On a 24 GB card with this model and batch, the options are:
- default FSDP2: fits with room to spare
- `--no-reshard`: faster, with 0.6 GB left
- `--ac`: frees memory for a bigger batch
