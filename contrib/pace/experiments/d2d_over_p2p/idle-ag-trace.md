# Why the idle 4-GPU 0-SM AllGather measures ~400 GB/s at 16 MiB/slot

**It is not a 400 GB/s NVLink ceiling.** The original PACE timing path reproduces the result. On this version, a four-rank, single-LSA AG interleaves two local copies, synchronization and three ordered peer reads **for every piece**. With 64 pieces, useful peer reads occupy only 66% of the measured GPU period. Larger slots both reduce the gaps and raise the active peer-copy rate. Increasing ring depth from two to four at a fixed slot size does not do this.

## Measurement and accounting

Each experiment used four GB300s on one tray with NV18 between every pair; driver 580.173.02, CUDA 13.5, PyTorch 2.15.0a0, NCCL 2.32.6. Same PACE extension (base `351f33fd` plus the default-off staging patch). No SM pressure, concurrent D2H, or other application on these GPUs. Tests are out-of-place: 1 GiB input and 4 GiB output per rank. **Useful busbw = 3 GiB / time per rank**, in decimal GB/s. Do not add Rx and Tx to compare a bidirectional wire rate to this metric.

- **Trace:** four-process, common-clock Nsight Systems 2026.5.2 trace, separate unprofiled runs, and the [native PACE FP32 benchmark snapshot](native/ag.py).
- **Slot sweep:** interleaved slot-size/depth sweep; separate NVLink Data Rx/Tx counter windows; unprofiled CUDA IPC copy-only tests.
- **Link calibration:** matched IPC tests of peer order and copy size; per-port counters for each pattern. These three experiments used different trays with the same topology: compare configurations within an experiment, not tenths of a percent across trays.

Each PACE configuration in the custom probes was checked in full against a PyTorch NCCL reference before timing. Separately, the original FP32 harness (automatic output allocation, 268435456 input elements/rank, timing-only `--no-check`) printed **399.58–399.79 GB/s** across the four ranks at 16 MiB/R4; PyTorch NCCL printed 609.26–610.46. On the same tray our preallocated benchmark gave 397.5 (PACE direct), 401.3 (cached graph), 558.9 (actual `AGComm(config=None)`, 128 MiB/R2), and 609.5 GB/s (PyTorch NCCL). These custom, **unprofiled** rates use 8 AGs per sync and the median of 15 slowest-rank samples. NCCL launched an SM `AllGather_RING` kernel on this run: it is a collective reference, not a CE bandwidth test.

There is a historical measurement trap worth distinguishing from this result: in `git show 351f33fd:contrib/pace/test/test_ag.py` lines 143–164, the helper's single-host branch divides the sum of active DtoD/PtoP durations by two. That is not elapsed AG time. In that revision `kineto_bench()` is **only called for multiple local teams**; the single-host `allgather bandwidth:` line uses CUDA events, not this helper. There is no evidence that an earlier PACE result used that formula.

## Where the GPU period went

Profiling was separate from wall timing. All four processes are in the same report; look for `detail/off16/r*/batch0`. Each process issued six warmups before the five marked calls. The analysis reconstructs the middle three contiguous GPU calls on all four ranks. It validates the order, payload size, direction, and nonoverlap of **every** marked memcpy. Each period begins at the preceding call's last memcpy end and ends at the current call's last memcpy end, including the inter-call gap. The table contains means over 12 rank-calls. The phases add to the period; these are not CPU API durations.

| Case | Pieces/AG | Local work or peer staging (c1) | Three useful peer reads (c2) | All gaps between copies | GPU period | Active c2 rate | c2 share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct off, 16 MiB/R4 | 64 | 0.644 ms | 5.180 ms | 2.005 ms | 7.829 ms | 621.8 GB/s | 66.2% |
| Cached graph off, 16 MiB/R4 | 64 | 0.589 ms | 5.207 ms | 2.314 ms | 8.110 ms | 618.6 GB/s | 64.2% |
| Direct off, 128 MiB/R2 | 8 | 0.632 ms | 4.481 ms | 0.322 ms | 5.435 ms | 718.9 GB/s | 82.5% |
| Direct **on**, 16 MiB/R4 | 64 | 5.137 ms | 5.187 ms | 2.076 ms | 12.400 ms | 621.1 GB/s | 41.8% |

- On the default route, one 16 MiB piece is `input → local send slot`, `input → own output`, then reads from `(rank+1,+2,+3)%4 → own output`. The trace has **128 DtoD + 192 PtoP** operations per rank per AG, not one contiguous 3 GiB receive. There are no user-kernel launches in the PACE ranges; activity types do not identify physical CE IDs. Cached graph replay has real `cuGraphLaunch` calls, not a fallback. Its ordered GPU work remains the same.
- **Why ~400?** `621.8 × 66.2% ≈ 411 GB/s` on the instrumented GPU timeline, consistent with the independently timed ~400. Of the 2.005 ms with no copy active **on this rank**, 0.925 ms is between c1 and c2, 0.825 ms is between the preceding c2 and the next c1, and 0.254 ms is between copies within c1/c2. These first two intervals *include* stream-ordered signal operations and scheduling; they are **not** a measurement of the GPU waiting on a remote rank for 1.75 ms. The sum of cross-rank c1-completion skew accounted for at least 0.192 ms on average; there was no observed lower-bound stall waiting for reuse of a slot four indices back. Commands for each middle call were already submitted well ahead of its GPU completion; CPU launch time is not the primary explanation for this sample.
- Compared with 16 MiB, the 128 MiB trace saves **2.394 ms**: **1.682 ms** fewer gaps, **0.699 ms** less time actually pulling the same 3 GiB, and only **0.013 ms** less local-copy time. Median peer-copy duration was ~26.9 µs at 16 MiB and ~186.2 µs at 128 MiB. Four ring positions are not four concurrent transfer streams.

## Isolate slot size and ring depth (no profiler)

Configurations were interleaved, with the same input, preallocated output, and validation. All numbers below are from the slot sweep with `d2d_over_p2p=False`.

| Slot per piece | Pieces per AG | Ring depth 2 busbw | Ring depth 4 busbw |
|---|---:|---:|---:|
| 16 MiB | 64 | 395.0 | 395.0 |
| 64 MiB | 16 | — | 552.4 |
| 128 MiB | 8 | 594.2 | 590.1 |
| 256 MiB | 4 | — | 621.7 |
| 512 MiB | 2 | 634.5 | — |

The four-local-rank [recommended configuration](../../pace/ag/agcomm.py) is 128 MiB/R2, not 16 MiB/R4. Gains from larger slots cost symmetric memory: the data ring is `slot_bytes × depth` per rank (plus signals, plus an optional stage slot). Here 128 MiB/R2 used 256 MiB of data ring; 512 MiB/R2 used 1 GiB. These settings are not a recommendation for small messages or for multi-LSA traffic.

## What really traversed NVLink?

Read-only `nvidia-smi nvlink -gt d` snapshots over a separate block of 64 warmed AGs, summed over 18 links **per GPU, per direction**. Rates use transmitted data bytes divided by the measured block time; the snapshots bracket the block and are outside the timer. A matched 0.5 s no-work window had zero byte deltas on all links. On each row all four GPUs agree at the precision shown.

| Configuration | Actual Rx **and**, separately, Tx per GPU per AG | Rx (Tx similar) | Useful busbw in that block |
|---|---:|---:|---:|
| 16 MiB/R4, off | 3.0000 GiB each | 397.8 GB/s | 397.8 GB/s |
| 128 MiB/R2, off | 3.0000 GiB each | 598.8 GB/s | 598.8 GB/s |
| 16 MiB/R4, on | 6.0000 GiB each | 556.3 GB/s | 278.2 GB/s |

All 18 links carried traffic. Across ports and GPUs the maximum/minimum byte ratio was <1.03 in each window. **The new option doubles fabric bytes** for the same useful output. It is not a way of increasing idle busbw even when its physical Rx/Tx rate is higher.

## What is a fair link reference?

The link calibration used the same mapped CUDA IPC addresses, one nonblocking stream per rank, no PACE signals and no local copies. Each active rank issued exactly 3 GiB per iteration. For the first two rows only the **issue order** changes: same 192 copies, 16 MiB each, same addresses, partners, and total payload. The equality check covers all bytes including untouched slices. Reported figures are median slowest-rank wall rates across interleaved samples; NVLink counters were sampled in a **separate** 32-iteration window.

| Read pattern (unless labeled push) | Useful peer payload / s |
|---|---:|
| 16 MiB: cycle +1, +2, +3 after every piece | **414.0 GB/s** |
| 16 MiB: read 64 pieces from one peer, then change peer | **594.2 GB/s** |
| 16 MiB: fixed neighbor, four GPUs simultaneously | 617.2 GB/s |
| 1 GiB: cycle over the three peers | 677.4 GB/s |
| 1 GiB: fixed neighbor, four GPUs simultaneously | 738.0 GB/s |
| 1 GiB: fixed neighbor, same directed edges, sender issues pushes | 774.4 GB/s |
| 1 GiB: **GPU 1 → GPU 0 only**, no other pair | **825.3 GB/s** (counter: 825.9 Rx at GPU 0, 825.9 Tx at GPU 1, zero on GPUs 2/3) |

This last row is a measured **single-pair one-direction** reference, not an AG target that the other rows must attain. Endpoint switching/order has a measurable cost in this four-party pattern even **without** PACE synchronization. In the slot sweep the no-signal, same-copy-order control with two local copies and three pulls reached only 379.0 GB/s with full immutable peer sources, or 382.1 with repeated immutable 64 MiB peer windows; local-only ran at 2.95 TB/s for its two copies. Removing synchronization changes peer alignment and memory locality; subtracting these times from PACE is **not** a valid estimate of wait cost. In particular, do not remove the waits on the real, changing ring. The order comparison isolates the software issue order, not which of peer alignment, locality or hardware scheduling explains the difference.

**Implication:** for idle throughput, try larger slots first. If 16 MiB slots are a hard constraint, a worthwhile next experiment is a *correct* grouped-peer schedule over several ready slots, with readiness and buffer-reuse dependencies preserved, or a preregistered output path. The 594.2 GB/s copy-only counterfactual is evidence to attempt it, not a measured speedup for a modified PACE operator. The repository's [published 722 GB/s NVL4 result](../../../../docs/perf/v2.32.3-1.md#ce-kernels---bus-bw-in-gbs-messagesize8gb) is NCCL's CE AG, not a measurement of this PACE schedule. An earlier PACE build, topology, or rank count would need its own trace for a historical comparison.

## Inspect or reproduce

The [capture workload](idle_ag_trace/probe.py) and [SQLite analysis](idle_ag_trace/analyze_trace.py) reproduce the four-rank trace and the GPU period breakdown above. The large binary traces are not required from the repository. Start in `contrib/pace` with PACE built, four local NVLink-connected GPUs and Nsight Systems:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
scripts="$PWD/experiments/d2d_over_p2p/idle_ag_trace"
run_dir=$(mktemp -d) && cd "$run_dir"
# Independent timing, including warmup and full output validation for each route.
torchrun --standalone --nproc-per-node=4 "$scripts/probe.py" --out idle.jsonl
# A single Nsight session gives all four processes a common clock.
nsys profile --sample=none --cpuctxsw=none --wait=all --trace=cuda,nvtx \
    --cuda-graph-trace=node --export=sqlite -o idle4 \
    torchrun --standalone --nproc-per-node=4 "$scripts/probe.py" --trace --out traced.jsonl
python3 "$scripts/analyze_trace.py" .
```

Open `idle4.nsys-rep` in Nsight Systems; search for `detail/off16/r0/batch0`, zoom into call 2, then compare `detail/recommended/r0/batch0`. The `issue/...` ranges identify **host enqueue**, not GPU completion. The analysis needs only the SQLite export and Python's standard library. `breakdown.csv` gives the GPU period and its components, `phase_rates.csv` gives per-phase duration quantiles, and `slots.csv` contains per-rank, per-piece timestamps in ns.
