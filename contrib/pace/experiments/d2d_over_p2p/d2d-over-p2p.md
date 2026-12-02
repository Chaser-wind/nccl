# 0-SM AllGather: local D2D vs. peer staging

`config.ag_zero_sm.d2d_over_p2p = True` is useful when local D2D cannot make progress alongside compute. It is not an idle-bandwidth optimization. It costs one extra slot per rank (128 MiB with the single-host recommended `slot_unroll=8192`) and adds NVLink traffic. Keep it off unless the application benefits.

## GB300 measurements

One tray with 4 × NVIDIA GB300, NV18 links between every pair, 152 SMs/GPU, driver 580.173.02. The extension and tests ran in the same ARM64 environment: PyTorch 2.15.0a0, CUDA 13.5, NCCL 2.32.6. Base revision: `351f33fd` plus the peer-staging changes.

64 MiB input / 256 MiB output per rank, ring depth 2. Each cell is **off → on**, in milliseconds from calling AG until GPU completion. For each sample we take the slowest rank, then report the median of 20 samples after 5 warmups; the order alternates off/on and on/off. The two rows use different slot sizes: compare the two routes **within** each cell, not direct submission against graphs.

| AG configuration | Idle | With full-SM compute | With pinned D2H (AG submitted first) |
|---|---:|---:|---:|
| Direct, recommended 128 MiB slot | 0.457 → 0.830 | 21.472 → **1.742** | 4.476 → 4.466 |
| Cached graph, 4 MiB slot (16 slots/input) | 1.170 → 1.430 | 21.144 → **1.451** | 2.559 → 2.784 |

- **Compute pressure:** a bounded ~20 ms FP32 kernel per GPU, not a one-SM sleep. SM IDs and GPU timestamps confirmed 2 × 1024-thread CTAs resident on each of 152 SMs for ~19.94 ms. The default AG finished *after* that workload; the peer route finished *during* it. The 12.3× / 14.6× ratios describe latency under this particular pressure, not standalone copy bandwidth or a training-step speedup.
- **D2H:** two 128 MiB transfers per rank between separate device and pinned host buffers, on a separate stream. The D2H work is pre-captured and submitted once; AG is not added to that graph. Submission order matters. With AG submitted first in the direct run, D2H measured **61.49 → 61.53 GB/s** (61.77 alone). In the cached-graph run it was **119.09 → 118.56 GB/s** (118.25 alone). These are slowest-rank rates and the standalone baseline differs across runs. With D2H submitted first, the minimum rank overlap fraction was zero for both routes, despite D2H being in flight at host AG submission. There was **no demonstrated end-to-end D2H benefit** here.
- **DMA, not just stream events:** a separate rank-0 Nsight Systems trace, direct submission, two measured calls per route, confirmed that when AG was issued first, P2P and D2H activity overlapped: 275–276 µs off vs. 534–545 µs on. No local D2D activity overlapped D2H in these samples. With D2H issued first neither route's memcpy activities overlapped D2H. These activity types do not identify physical copy-engine IDs.

## 1 GiB input, 16 MiB slots, ring depth 4

Follow-up on the same hardware configuration and software stack (4 × GB300, NV18). Each rank contributed **1 GiB** and received **4 GiB**. `slot_unroll=1024`, `nvl_ring_size=rdma_ring_size=4`: 64 pieces per AG, 16 trips around the ring. Shared allocation per rank was 68 MiB off / 84 MiB on. Each rank checked its **entire 4 GiB output byte-for-byte** against PyTorch NCCL on both PACE routes, with direct submission and graphs.

**Sustained idle throughput:** eight calls per synchronization, preallocated buffers, five warmups, 20 measured batches. Each sample uses the slowest rank's elapsed time per AG; the table uses the median sample. As in nccl-tests, `algbw = 4 GiB / time` and `busbw = 3 GiB / time` in decimal GB/s per rank. The latter is *useful* remote payload, not a link counter that includes staging. The torch NCCL baseline is eager in both runs (not captured in a graph).

| Route | ms/AG | algbw (GB/s) | busbw (GB/s) |
|---|---:|---:|---:|
| PACE direct, off | 7.953 | 540.0 | 405.0 |
| PACE direct, on | 11.770 | 364.9 | 273.7 |
| PACE cached graph, off | 8.011 | 536.1 | 402.1 |
| PACE cached graph, on | 11.793 | 364.2 | 273.2 |
| PyTorch NCCL (two runs) | 5.296–5.297 | 810.9–811.1 | 608.2–608.3 |

**Isolated calls** (same slowest-rank, median-of-20 convention; off → on):

| Condition | Direct AG (ms) | Cached graph AG (ms) |
|---|---:|---:|
| Idle | 7.978 → 11.812 | 8.315 → 11.965 |
| ~20 ms of full-SM compute | 28.077 → 11.832 | 28.143 → 12.001 |
| Pinned D2H submitted first | 12.443 → 16.199 | 12.495 → 16.189 |
| AG submitted before pinned D2H | 10.961 → 14.783 | 11.199 → 14.915 |

Under compute, the direct staged run retained **272.2 GB/s busbw**, versus 114.7 off; it finished within the ~20 ms compute interval, rather than ~8.1 ms after it. With two 128 MiB pinned D2H copies/rank, D2H was ~61 GB/s on both routes in both orders. Ring depth 4 makes four staging positions in the **data ring**, not four parallel copy streams. On this tray each rank issues 3 P2P reads per input piece by default; the opt-in route adds 1 P2P write and 2 P2P reads in place of 2 local copies, on the same ordered copy stream. The extra link traffic is consistent with the lower idle throughput.

The [four-rank idle GPU trace and link-counter analysis](idle-ag-trace.md) explains the ~405 GB/s result and separates slot size, ring depth and peer issue order.

Reproduce from `contrib/pace`, after building PACE (add `--graph` for the second run):

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exp="$PWD/experiments/d2d_over_p2p"
cd "$(mktemp -d)"  # keep results outside the checkout
torchrun --standalone --nproc-per-node=4 "$exp/bench_ag_d2d_over_p2p.py" \
    --mib 1024 --unroll 1024 --ring 4 --warmup 5 --repeats 20 --batch-iters 8 \
    --verify-payload --out direct-1g-r4.jsonl
```

## Correctness and route checks

- 1-rank direct and graph both returned correct results; the flag added **zero** bytes. Two- and four-rank tests compared against PyTorch NCCL, including async completion, tensor lists and preallocated outputs. The dedicated regression also checked nonaligned lengths and pointers, sentinels around outputs, multiple ring wraps, changing input and output addresses and the exact extra slot size.
- On 4 ranks, rank 0's activity for three single-piece calls was **6 DtoD + 9 PtoP** off, **0 DtoD + 18 PtoP** on, in both direct and cached-graph runs. An independent Nsight trace of the regression saw two captures/instantiations, eight graph launches and 231 memcpy-node updates across the two routes: replay was not silent direct fallback.
- Forced two LSA teams of size 2 on the **same** tray. The NCCL window/GIN path passed the NCCL reference, including a multi-slot tail. The same trace check gave **9 DtoD + 6 PtoP** off, **0 DtoD + 21 PtoP** on; that includes the local receive-slot copy after GIN. This exercises multi-LSA logic, not multi-host fabric performance.
- Out-of-scope control: with `num_sms=1` the allocation was identical off/on and 4,096 FP32 elements passed in both. At 65,537 elements the SM ring reported `CUDA_ERROR_MISALIGNED_ADDRESS` in **both** runs. The 0-SM path passed that length; this change does not fix the SM ring's alignment behavior.

## Reproduce

From `contrib/pace` in a supported build environment, rebuild the extension as described in the [PACE README](../../README.md), then run:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exp="$PWD/experiments/d2d_over_p2p"
cd "$(mktemp -d)"  # keep results outside the checkout
torchrun --standalone --nproc-per-node=1 "$exp/bench_ag_d2d_over_p2p.py" --check-only
torchrun --standalone --nproc-per-node=4 "$exp/bench_ag_d2d_over_p2p.py" \
    --mib 64 --unroll 8192 --warmup 5 --repeats 20 --out direct.jsonl
torchrun --standalone --nproc-per-node=4 "$exp/bench_ag_d2d_over_p2p.py" \
    --graph --mib 64 --unroll 256 --warmup 5 --repeats 20 --out graph.jsonl

# Optional: requires NCCL window/GIN support and two effective LSA teams.
PACE_USE_DEVICE_ID=1 NCCL_LSA_TEAM_SIZE=2 python "$exp/native/ag.py" \
    --num-processes 4 --num-sms 0 --split-intra 2 --use-ring --unroll 2 \
    --nvl-ring 2 --rdma-ring 2 --seq-len 4096 65537 --no-bench --d2d-over-p2p
```

The benchmark records each rank-aggregated sample, medians, SM residency, D2H throughput and the fraction of each stream interval overlapped. When profiling, use its `pace-check/...` and `pace-bench/...` NVTX ranges; do not use profiler timings as unprofiled latency results.
