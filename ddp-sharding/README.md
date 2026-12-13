# Distributed Training: DDP & Sharding

Scale training from one GPU to two with PyTorch DistributedDataParallel (DDP), then use sharding (ZeRO / FSDP2) to fit models that DDP can't. The goal is a working 2-GPU DDP job, a measured DDP-vs-FSDP memory comparison, and a note on why distributed training is a networking problem.

Budget: about 3 weekends and $15–25 of rented GPU time.

## Tasks (in this order)

| # | Task | Where it runs | Time | GPU cost | Status |
|---|------|---------------|------|----------|--------|
| 1 | [Work through a PyTorch DDP tutorial](task1-ddp-tutorial/) | Laptop, CPU only (`gloo`) | 4–6 h | $0 | ✅ |
| 2 | [Run a real multi-GPU training job](task2-multi-gpu/) | RunPod, 2× RTX 4090 | 3–4 h | ~$5–8 | ✅ |
| 3 | [Study sharding: ZeRO paper + FSDP2](task3-fsdp/) | Reading, then the same pod | 6–8 h | ~$8–15 | ✅ |
| 4 | [Note connecting sharding to networking](task4-networking/NOTES-networking.md) | Writing | 2–3 h | $0 | ☐ |

Why this order: the tutorial teaches the DDP setup for free on CPU, and the real run makes it concrete. Sharding only makes sense once you've seen DDP run out of memory, and the networking note needs numbers from your own runs.

**Results so far:**
- **Task 2:** DDP on 2× RTX 4090 reached ~70% scaling efficiency. The missing 30% is gradient sync over a ~3.5 GB/s PCIe/SHM link.
- **Task 3:** FSDP2 cut Qwen3-0.6B's memory by 39%. It trained Qwen3-1.7B, which DDP couldn't fit (out of memory).

## Setup for the whole topic

- Track every run in MLflow or W&B: images/sec, peak memory, epoch or step time.
- RunPod: PyTorch 2.x image, 2× RTX 4090, 50 GB volume. Check the current hourly rate before each session (roughly $1–2/hour for the pair).
- **Stop the pod the moment a run finishes.** Idle GPUs are where the budget goes.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| Job hangs at the first step on 2× 4090 | GPU-to-GPU direct transfer (P2P) isn't supported on consumer cards | `export NCCL_P2P_DISABLE=1`, then rerun with `NCCL_DEBUG=INFO` to confirm the transport |
| macOS: `torchrun` hangs before the workers start, repeating `IPv6 network addresses of (...in-addr.arpa, <port>) cannot be retrieved` | `torchrun` uses the Mac's full network name, which resolves to a non-existent `in-addr.arpa` address | Add `--local-addr=127.0.0.1`: `torchrun --standalone --local-addr=127.0.0.1 --nproc_per_node=2 train_ddp.py` |
| `Address already in use` | An old `torchrun` is still running, or two jobs share a port | `pkill -f torchrun`, or use `--standalone` / a different `--master_port` |
| Both ranks report identical losses | Missing `DistributedSampler`, so both see the same data | Add the sampler and call `set_epoch(epoch)` |
| `Expected to have finished reduction in the prior iteration` | Some parameters got no gradient this step | Fix the model, or pass `find_unused_parameters=True` (slower) |
| NCCL watchdog timeout | One rank crashed or is stuck; the others wait forever | Read every rank's log, not just rank 0's |
| Checkpoint keys start with `module.` | Saved the DDP wrapper instead of the model | Save `model.module.state_dict()` |
| One GPU's utilization much lower | Data loading can't keep up | More `num_workers`, `pin_memory=True` |
| CUDA out of memory under DDP | Full model + optimizer copy on each GPU | Smaller batch, activation checkpointing, or move to FSDP2 |
| `Invalid HF URI ... Repository id must be 'namespace/name'` | Newer `huggingface_hub` rejects bare dataset IDs like `wikitext` | Use the full ID: `Salesforce/wikitext` |
| `429 Too Many Requests` from huggingface.co on a pod | Unauthenticated requests from a shared pod IP get rate-limited (transformers also tries to fetch Hub kernels) | `export USE_HUB_KERNELS=0`, set `HF_TOKEN`, and once everything is cached set `HF_HUB_OFFLINE=1` |
| `can't open file '.../FSDP2/train.py'` | PyTorch's FSDP2 example script is called `example.py` | `torchrun --nproc_per_node 2 example.py` |

## Questions

- [ ] Walk me through what happens in one DDP training step, from data loading to optimizer step.
- [ ] Why does DDP overlap gradient communication with the backward pass, and what are buckets for?
- [ ] A 7B model won't fit on an 80 GB GPU for training. Show the memory math and pick a strategy.
- [ ] What are ZeRO stages 1, 2 and 3? Which costs extra communication, and why?
- [ ] FSDP vs DDP: when would you choose DDP even though FSDP saves memory?
- [ ] Your scaling efficiency on 8 GPUs is 60%. How do you find the bottleneck?
- [ ] How does the GPU interconnect (PCIe vs NVLink vs InfiniBand) change your parallelism choices?
- [ ] What's the difference between data, tensor and pipeline parallelism, and where does FSDP fit?

## Checklist

- [x] Task 1: DDP script runs on CPU with 2 processes, weight sums match, README questions answered
- [x] Task 2: 2-GPU run complete, results table filled, checkpoint reloads on one GPU
- [x] Task 3: memory table derived by hand, measured results roughly match
- [ ] Task 4: networking note written with your own measured numbers
- [ ] Results tables filled in and committed
- [ ] All 8 questions answered out loud once

## Sources

- [PyTorch DDP video series](https://docs.pytorch.org/tutorials/beginner/ddp_series_intro.html)
- [Getting Started with Distributed Data Parallel](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [DistributedDataParallel API docs](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)
- [Getting Started with FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [fully_shard API docs](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) (Rajbhandari et al., 2019)
- [NVIDIA nccl-tests](https://github.com/NVIDIA/nccl-tests)
