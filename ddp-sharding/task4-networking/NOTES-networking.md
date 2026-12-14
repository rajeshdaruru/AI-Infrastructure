# Distributed Training Is a Networking Problem

On two RTX 4090s, about 30% of every DDP training epoch went to moving gradients, not computing. The GPUs sat waiting on a 3.5 GB/s link. Picking a parallelism strategy really means picking a traffic pattern, and the interconnect decides what that pattern costs.

## (a) Training as traffic: what moves each step

- **DDP:** the GPUs **all-reduce** their gradients so every replica takes the same step. One full gradient's worth of bytes crosses the link every step, whatever the batch size.
- **FSDP2:** each GPU stores 1/N of the model. The GPUs **all-gather** each layer's weights in forward and again in backward, then **reduce-scatter** the gradients. That's 1.5× DDP's traffic at equal precision.
- **Optimizer step:** no traffic.

A ring all-reduce is a reduce-scatter followed by an all-gather. In each reduce-scatter step, every GPU sends one chunk to its neighbour and adds the one it receives:

```
        chunk c0 →
   GPU0 ─────────▶ GPU1
    ▲                │
    │ c3             │ c1
    │                ▼
   GPU3 ◀───────── GPU2
        ← chunk c2

After N−1 steps, each GPU holds one fully summed chunk.
```

Every link is busy in every step, so rings use all the bandwidth.

## (b) The mapping

| Training concept | What actually moves | Networking equivalent |
|------------------|---------------------|-----------------------|
| All-reduce (DDP) | Every GPU's gradients, averaged and returned to all | Full-mesh sync, done as a ring so every link is used at once |
| Reduce-scatter + all-gather (FSDP) | Gradient slices out, weight slices in, every layer | Scatter/gather: the two halves of an all-reduce |
| Gradient buckets (~25 MB) | Many small tensors grouped into one send | Batching packets to amortize per-message overhead |
| Overlap comm with compute | The next bucket sends while backward keeps running | Pipelining: keeping the link busy |
| NVLink vs PCIe vs InfiniBand/EFA | The link the bytes travel on | Fabric choice: intra-host vs inter-host bandwidth |

## (c) My measurements

```
bytes sent per GPU = 2(N-1)/N · S
time ≈ 2(N-1)/N · S/B  +  2(N-1)·α
```

| Input | Value | Source |
|-------|-------|--------|
| GPU interconnect (`nvidia-smi topo -m`) | `NODE`: PCIe across two host bridges, no NVLink; NCCL picked `SHM` (via CPU memory) | Task 2 |
| Measured bus bandwidth B at 1 GB | 3.41 GB/s (flat at 3.4–3.6 GB/s from 4 MB up) | Task 2, nccl-tests |
| Gradient size S | 45 MB (ResNet-18, 11.2M params × 4 B) | model parameters × bytes per gradient |
| Predicted all-reduce time | 13 ms per step (N = 2, so each GPU sends S once: 45 MB ÷ 3.5 GB/s) | formula |
| Measured step time | 33 ms per step on 2 GPUs vs 23 ms of compute, so **~10 ms of sync per step** | Task 2 (batch 128) |

The prediction holds: 13 ms of traffic, ~3 ms of it hidden by overlap, leaves ~10 ms of waiting per step. Across an epoch, that's 196 syncs × 13 ms ≈ 2.5 s on top of 4.5 s of compute. The model predicts 7.0 s; I measured 6.5 s. At batch 256 there are half as many syncs: predicted 4.5 s, measured 4.5 s. Scaling efficiency stayed at **~70%** either way.

The other runs fit the same picture:
- **Bucket size (5 / 25 / 100 MB):** changed throughput by under 2%. Batching messages only helps when latency is the cost, and here bandwidth was.
- **Batch 64:** twice as many syncs for the same data, and efficiency fell to 38%.
- **Task 3 (different pod, `PHB`, still `SHM`):** step times follow the bytes moved. FSDP2 on Qwen3-1.7B moves about 6.9 GB per GPU per step. Skipping the backward all-gather (`reshard_after_forward=False`) cuts that by 25%, and step time fell by 20.5%. I didn't measure this pod's bandwidth; the step times imply about 5 GB/s.

Why NVLink and InfiniBand clusters exist: on NVLink (hundreds of GB/s), the same 45 MB sync takes well under a millisecond and disappears behind the backward pass. On my link it cost a third of the training time. Consumer cards without P2P make DDP slow; they don't make it wrong.

## (d) What changes at multi-node scale

Between servers, traffic leaves NVLink for the network (InfiniBand or EFA, roughly 50 GB/s per NIC), an order of magnitude slower. A ring is only as fast as its slowest link, so the inter-host hop sets everyone's pace.

- **As N grows,** the bandwidth term stays flat (2(N−1)/N approaches 2), but the latency term 2(N−1)·α keeps growing. That's why NCCL switches to trees at scale.
- **Collectives become hierarchical:** GPUs reduce inside each node over NVLink first, and only one copy per node crosses the network.
- **FSDP's extra traffic hurts across nodes.** Hybrid sharding (HSDP) shards within a node and replicates across nodes, keeping the all-gathers on NVLink.
- **Stragglers:** every sync waits for the slowest GPU or link. It's tail latency, as in any distributed system.
