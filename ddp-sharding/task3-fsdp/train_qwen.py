"""DDP vs FSDP2 on Qwen3: measure peak memory and step time per GPU.

Run on the 2-GPU pod (one process per GPU):

    # DDP: every GPU holds the full model + grads + AdamW state
    torchrun --standalone --nproc_per_node=2 train_qwen.py --mode ddp  --model Qwen/Qwen3-0.6B

    # FSDP2: every GPU holds 1/N of everything (ZeRO-3)
    torchrun --standalone --nproc_per_node=2 train_qwen.py --mode fsdp --model Qwen/Qwen3-0.6B

    # Bigger model: DDP should run out of memory, FSDP2 should fit
    torchrun --standalone --nproc_per_node=2 train_qwen.py --mode ddp  --model Qwen/Qwen3-1.7B
    torchrun --standalone --nproc_per_node=2 train_qwen.py --mode fsdp --model Qwen/Qwen3-1.7B

    # Keep full weights after forward (behaves like ZeRO-2): more memory, faster
    torchrun --standalone --nproc_per_node=2 train_qwen.py --mode fsdp --model Qwen/Qwen3-1.7B --no-reshard

    # Save a checkpoint with torch.distributed.checkpoint and reload it
    torchrun --standalone --nproc_per_node=2 train_qwen.py --mode fsdp --save ckpt_fsdp

Needs: pip install "transformers>=4.51" datasets
"""

import argparse
import os
import time

# Plain PyTorch layers only: don't download optimized kernels from the HF Hub. Downloading them gets
# rate-limited (HTTP 429) on shared pod IPs, and they would blur the DDP vs FSDP comparison.
# Must be set before transformers is imported.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
import transformers
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

GB = 1024**3


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["ddp", "fsdp"], required=True)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4, help="sequences per GPU")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5, help="steps left out of the step-time average")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--data", choices=["wikitext", "random"], default="wikitext")
    p.add_argument("--no-reshard", action="store_true", help="FSDP2: reshard_after_forward=False (ZeRO-2-like)")
    p.add_argument("--ac", action="store_true", help="activation checkpointing (recompute activations in backward)")
    p.add_argument("--save", default="", help="directory for a DCP checkpoint; empty = don't save")
    return p.parse_args()


def log(rank, msg):
    print(f"[rank {rank}] {msg}", flush=True)


# --------------------------------------------------------------------- data
def build_dataset(args, tokenizer, rank):
    """Token blocks of seq_len. Rank 0 downloads first, the others read from the cache."""
    if args.data == "random":
        g = torch.Generator().manual_seed(0)
        n = args.batch_size * 2 * (args.steps + 1)
        return TensorDataset(torch.randint(0, tokenizer.vocab_size, (n, args.seq_len), generator=g))

    from datasets import load_dataset

    if rank != 0:
        dist.barrier()
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")   # new hub needs owner/name
    if rank == 0:
        dist.barrier()

    text = "\n".join(t for t in ds["text"] if t.strip())
    ids = torch.tensor(tokenizer(text)["input_ids"])
    n_blocks = len(ids) // args.seq_len
    return TensorDataset(ids[: n_blocks * args.seq_len].view(n_blocks, args.seq_len))


# -------------------------------------------------------------------- model
def build_model(args, device, mesh):
    # fp32 master weights: 4 (weight) + 4 (grad) + 8 (AdamW) = 16 bytes per parameter,
    # the same 16 bytes as the ZeRO paper's mixed-precision table.
    # transformers >= 4.56 calls the argument `dtype`; older versions call it `torch_dtype`.
    dtype_kw = "dtype" if tuple(int(v) for v in transformers.__version__.split(".")[:2]) >= (4, 56) else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation="sdpa", **{dtype_kw: torch.float32})
    model.config.use_cache = False
    if args.ac:
        # transformers v5 renamed gradient_checkpointing_enable to activation_checkpointing_enable
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable()
        else:
            model.gradient_checkpointing_enable()
    model.to(device)

    if args.mode == "ddp":
        return DDP(model, device_ids=[device.index])

    # FSDP2: compute in bf16, average gradients in fp32.
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    reshard = not args.no_reshard
    for layer in model.model.layers:            # one all-gather / reduce-scatter group per decoder layer
        fully_shard(layer, mesh=mesh, mp_policy=mp, reshard_after_forward=reshard)
    fully_shard(model, mesh=mesh, mp_policy=mp, reshard_after_forward=reshard)  # embeddings, final norm, lm_head
    return model


def unwrap(model):
    return model.module if isinstance(model, DDP) else model


# --------------------------------------------------------------- checkpoint
def local(t):
    return t.to_local() if isinstance(t, DTensor) else t


def save_and_reload(model, path, rank):
    """Every rank writes its own shard with DCP, then loads it back and checks it matches."""
    sd = unwrap(model).state_dict()
    dcp.save(sd, checkpoint_id=path)
    dist.barrier()
    log(rank, f"saved DCP checkpoint to {path}/")

    fresh = {k: torch.zeros_like(v) for k, v in sd.items()}   # same shapes / shards, all zeros
    dcp.load(fresh, checkpoint_id=path)
    same = all(torch.equal(local(fresh[k]), local(sd[k])) for k in sd)
    log(rank, f"reloaded {len(fresh)} tensors, match original: {same}")


# --------------------------------------------------------------------- main
def main():
    args = parse_args()
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)   # tells NCCL which GPU is ours (no barrier warning)
    mesh = init_device_mesh("cuda", (world_size,))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dataset = build_dataset(args, tokenizer, rank)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=0)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, drop_last=True, pin_memory=True)

    model = build_model(args, device, mesh)
    n_params = sum(p.numel() for p in unwrap(model).parameters())   # FSDP2 reports full sizes
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    if rank == 0:
        label = args.mode + (" no-reshard" if args.no_reshard else "") + (" +AC" if args.ac else "")
        log(rank, f"{label}  model={args.model}  params={n_params / 1e9:.2f}B  world_size={world_size}  "
                  f"batch={args.batch_size}x{args.seq_len} per GPU  predicted model state per GPU: "
                  f"DDP {16 * n_params / GB:.1f} GB / FSDP {16 * n_params / world_size / GB:.1f} GB")
        log(rank, f"memory after model load: {torch.cuda.memory_allocated() / GB:.2f} GB")

    torch.cuda.reset_peak_memory_stats()
    model.train()
    step, times, epoch = 0, [], 0
    try:
        while step < args.steps:
            sampler.set_epoch(epoch)
            for (x,) in loader:
                if step >= args.steps:
                    break
                x = x.to(device, non_blocking=True)
                torch.cuda.synchronize()
                t0 = time.perf_counter()

                if args.mode == "ddp":
                    with torch.autocast("cuda", dtype=torch.bfloat16):   # match FSDP2's bf16 compute
                        loss = model(input_ids=x, labels=x).loss
                else:
                    loss = model(input_ids=x, labels=x).loss
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)

                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                if step >= args.warmup:
                    times.append(dt)
                if rank == 0 and (step % 5 == 0 or step == args.steps - 1):
                    log(rank, f"step {step:3d}  loss {loss.item():.4f}  {dt:.3f}s  "
                              f"peak {torch.cuda.max_memory_allocated() / GB:.2f} GB")
                step += 1
            epoch += 1
    except torch.OutOfMemoryError:
        log(rank, f"CUDA OUT OF MEMORY at step {step}  (peak before failing: "
                  f"{torch.cuda.max_memory_allocated() / GB:.2f} GB, GPU total: "
                  f"{torch.cuda.get_device_properties(device).total_memory / GB:.1f} GB)")
        raise SystemExit(1)

    peak = torch.cuda.max_memory_allocated() / GB
    reserved = torch.cuda.max_memory_reserved() / GB
    avg = sum(times) / max(len(times), 1)
    tokens_per_sec = args.batch_size * args.seq_len * world_size / avg
    log(rank, f"RESULT peak allocated {peak:.2f} GB  peak reserved {reserved:.2f} GB  "
              f"step time {avg:.3f}s  ({tokens_per_sec:,.0f} tokens/s total)")

    if args.save:
        save_and_reload(model, args.save, rank)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
