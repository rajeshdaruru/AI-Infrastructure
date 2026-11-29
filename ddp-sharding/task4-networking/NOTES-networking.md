# Distributed Training Is a Networking Problem

<!--
Template for Task 4. Keep the final note under 600 words, use your own numbers from
Tasks 2 and 3, and rewrite the opening until it answers "so what?".
Add one diagram: GPUs in a ring, with arrows for one reduce-scatter step (a photo of a sketch is fine).
-->

_TODO: opening, one or two sentences that answer "so what?"_

## (a) Training as traffic: what moves each step

_TODO_

## (b) The mapping

Trim to the 5 rows you can speak to best.

| Training concept | What actually moves | Networking equivalent |
|------------------|---------------------|-----------------------|
| All-reduce (DDP) | Every GPU's gradients, averaged and returned to all | Full-mesh sync; done as a ring to use every link at once |
| Reduce-scatter + all-gather (FSDP) | Gradient slices out, weight slices in, every layer | Scatter/gather; the two halves of an all-reduce |
| Ring vs tree algorithms (NCCL) | Same data, different paths | Routing choice: rings win on bandwidth, trees on latency at large scale |
| Gradient buckets (~25 MB) | Many small tensors grouped into one send | Batching packets; amortizing per-message overhead like a larger MTU |
| Overlap comm with compute | Next bucket sends while backward keeps running | Pipelining; keeping the link busy |
| NVLink vs PCIe vs InfiniBand/EFA | The link the bytes travel on | Fabric choice and oversubscription; intra-host vs inter-host |
| Multiple NCCL channels | One collective split over parallel streams | Bundling several tunnels to fill the pipe |
| Straggler GPU | Everyone waits for the slowest rank at each sync | Tail latency; one congested path stalls the flow |

## (c) My measurements

A ring all-reduce of S bytes across N GPUs sends this much per GPU, which is why bandwidth, not latency, sets the cost for large models (B = link bandwidth, α = per-message latency):

```
bytes sent per GPU = 2(N-1)/N · S
time ≈ 2(N-1)/N · S/B  +  2(N-1)·α
```

| Input | Value | Source |
|-------|-------|--------|
| GPU interconnect (`nvidia-smi topo -m`) | | Task 2 |
| Measured bus bandwidth B at 1 GB | GB/s | Task 2, nccl-tests |
| Gradient size S | MB | model parameters × bytes per gradient |
| Predicted all-reduce time | ms | formula |
| Measured step time | ms | Task 2 / Task 3 results |

_TODO: prediction vs measurement on PCIe 4090s, and why NVLink/InfiniBand clusters exist._

## (d) What changes at multi-node scale

_TODO: the inter-host link becomes the bottleneck._
