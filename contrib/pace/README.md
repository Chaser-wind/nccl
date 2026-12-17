# PACE — Parallelism-Aware Collective Engine

PACE is a parallelism-aware collective and point-to-point communication engine for LLM training, inference, and RL weight resharding.
It fuses the memory operations that frameworks otherwise insert around communication — layout conversion, arbitrary 3-D strided reads, dtype casting, scaling, and multi-tensor packing/unpacking — directly into the communication kernels, and exposes a *parallelism* interface rather than a traditional contiguous-buffer collective interface: a compute kernel's output feeds straight into PACE, and PACE's output is consumed directly by the next kernel.

PACE is built strictly on top of NCCL's public host and **GIN (GPU Interface for Networking) / LSA (Load/Store Accessible)** device APIs (`nccl.h`, `nccl_device.h`, `nccl_device/*.h`), with zero modifications to NCCL core.

This `contrib/` entry provides four communication engines:

* **All-Gather (`AGComm`)** — FSDP/FSDP2 parameter all-gather (multi-tensor list, on-the-wire `fp32→bf16` cast, NVLS hardware multicast, bidirectional Ring-TMA, and true 0-SM Copy-Engine + Host IB Verbs).
* **Reduce-Scatter (`RSComm`)** — FSDP/FSDP2 gradient reduce-scatter (multi-tensor list, `fp32`/`bf16` input/output conversion, `SUM`/`AVG`/`PREMUL_SUM` + pre/post scaling, NVLS hardware `multimem.ld_reduce`, and pipelined TMA/ThreadCopy Ring).
* **Scatter-Gather (`SGComm`)** — Ulysses-CP All-to-All (`(S, H, D) ↔ (S/P, H·P, D)`) with a 4-warp hardware **3-D TMA** kernel supporting arbitrary 16-byte-aligned 3-D strided inputs (e.g. `qkv[:, 0, :, :]`, `qkv[:, :, 0, :]`, `(H, S, D).transpose(0, 1)`) at zero copy-in/copy-out overhead, plus 0-SM Copy-Engine + Host IB Verbs.
* **Pipeline Parallelism & RL Weight Resharding (`PPComm`)** — True one-sided P2P (`send`, `recv`, `isend`, `irecv`, `send_recv`, `batch_isend_irecv`) over self-managed ring buffers (zero `ncclSend`/`ncclRecv`), supporting both **0-SM** (Copy-Engine + Host IB Verbs) and **SM-resident** (TMA/ThreadCopy + GPU-initiated one-sided GIN RDMA) modes, plus a deterministic **cross-parallelism RL weight resharding planner & executor** (`plan_reshard`, `reshard`).
* **Unified Communicator (`PaceComm`, `PaceCap`)** — Single communicator initialized with a selectable capability subset (`PaceCap.AG | RS | SG | PP` or `("ag", "rs", ...)`), sharing ONE data buffer (`max` across enabled capabilities — saving **55%–67% HBM** vs separate comms), ONE `ncclComm`/`ncclWindow_t`/`multimem_ptr`/`ncclDevComm`, disjoint per-capability signal arenas & GIN signal bases, and automatic GPU-stream-resident drain + cross-rank `barrier()` on cross-collective buffer reuse (`6.5 μs` on `1×4 NVLink`, `22.4 μs` on `2×4 IB`, `48.8 μs` on `2×4 Pure RDMA`, zero overhead on same-collective calls).

## Maintainers

| Maintainer | Area |
|---|---|
| @Chaser-wind | All |
| @Gaojiaqi | All |

## Release Notes

### v0.2.0

* **Pure C++20 Host Extension + Runtime DeepJIT Compilation**: Removed all AOT `.cu` files, `-rdc`/`-dlink`, and generated template TUs (`scripts/gen_*_inst.py`). `pace_cpp` now builds in ~10 seconds as a pure C++20 host extension and compiles architecture-specific CUBINs on demand via vendored [DeepJIT](csrc/third_party/deep_jit/) with content-addressed disk caching (`PACE_JIT_*`).
* **Automatic TMA / ThreadCopy Backend Split (`kernel_backend`)**: Automatically selects Hopper/Blackwell hardware **TMA** (`sm_90a`, `sm_100a`, `sm_103a`) or **ThreadCopy** (pre-Hopper / consumer Blackwell `sm_120`), overridable via `CommConfig.kernel_backend` or `PACE_KERNEL_BACKEND`.
* **NVLS Hardware Multicast (`multimem`) for AG & RS**: Added Producer/Consumer NVLS Multimem kernels (`multimem.st.v4` for AG including fused `fp32→bf16` with decoupled `multimem.st` / local store bursts, `multimem.ld_reduce.v4` for RS across all 4 `bf16`/`fp32` combinations with 16× `v4` compact 256T P/C on `Nlr <= 4` and 8× `v4` 512T P/C on larger domains), adaptive `kSubBytes` P/C chunking (`~1 MiB / Nlr`), and Blackwell 256-bit `v8` local HBM copies. Communication buffers automatically use zero-overhead IPC (`cudaMalloc` + `cudaIpc`) on single-node when NVLS is not active and CUDA VMM (`ncclMemAlloc` + `ncclCommWindowRegister`) otherwise, with automatic launch-time fallback whenever `multimem_ptr` is unavailable.
* **4-Warp Hardware 3-D TMA Any-Topology SG Kernel**: Replaced separate contiguous/strided SG paths with a unified 4-warp (128T) / 6-warp (192T multi-node) 7-stage hardware 3-D TMA kernel (`kStoreDepth=5`) with batched `fence.release.sys` + parallel warp-lane `st.relaxed.sys.global` signaling. Accepts contiguous, `strided_S`, `strided_H`, `strided_S+H`, and transposed `(H, S, D).transpose(0, 1)` views across single-rank, NVL hypernodes, pure RDMA, and hierarchical NVL+RDMA.
* **New `PPComm` & RL Weight Resharding (`pace.pp`)**: Added `PPComm` with true one-sided `send()` semantics (completes immediately while un-received data fits in the per-peer ring buffer), SM-resident TMA/ThreadCopy + GPU-side one-sided `ncclGin` (`NCCL_GIN_CONNECTION_FULL`), 0-SM Copy-Engine + Host IB Verbs, and `plan_reshard` / `reshard` supporting arbitrary `(PP, FSDP/DP, TP, EP)` meshes with `NODE_AWARE` two-stage RDMA traffic reduction.
* **True 0-SM Multi-Node Host IB Verbs & `d2d_over_p2p`**: Added an optional `dlopen`'d `libibverbs` / `libmlx5` GPUDirect RDMA host progress thread (`PACE_ZERO_SM_RDMA_BACKEND=auto|ib_verbs|gin_cord`) so multi-node 0-SM AG/SG consume strictly 0 SMs, plus `d2d_over_p2p` staging on AG & SG 0-SM to avoid local D2D copy-engine contention.
* **NCCL-Aligned SM Budgets, `p2p_domain_size` & Pure-RDMA Tuning**: Aligned default SM recommendations to NCCL's CUPTI-profiled SM budgets (`32` SMs intranode/NVL hypernodes, `16–32` SMs multi-node NVL+IB, `16` SMs pure RDMA), added `CommConfig.p2p_domain_size` / `PACE_P2P_DOMAIN_SIZE`, and added dynamic sub-slotting for RS Mode 3 and SG Regime C.

### v0.1.0

* Initial release of PACE `contrib/pace` with AOT-compiled `AGComm`, `RSComm`, and `SGComm` built on NCCL GIN.

## Motivation

In LLM training and inference, a surprisingly large share of compute cycles is spent *gluing* compute kernels and communication kernels together rather than on useful work inside either.

The mismatch lies in memory layout and dtype. On one side, a compute kernel's output often spans multiple non-contiguous regions (e.g., per-parameter lists in FSDP2 or QKV-split views in attention) or lives in a different dtype (`fp32` master weights vs `bf16` wire format). On the other side, collective outputs arrive in rank-major order while downstream operators expect token-major or per-parameter layouts, forcing frameworks to insert `cast`, `cat`, `transpose`, `permute`, and `contiguous` passes around every communication step. These glue ops perform zero FLOPs yet add extra HBM passes, kernel launches, and synchronization points — often accounting for **up to ~10% of end-to-end training time** and cutting effective communication throughput by **2× or more** on high-bandwidth NVLink fabrics.

PACE absorbs these prologue and epilogue memory operations directly into the communication kernels so frameworks pass compute outputs straight in and consume collective outputs straight out.

## Collectives & Capabilities

Every PACE collective is structured as three fused stages — **prologue**, **communication**, and **epilogue**:

| Capability | `AGComm` (FSDP AG) | `RSComm` (FSDP RS) | `SGComm` (Ulysses-CP) | `PPComm` (PP / RL Reshard) |
|---|---|---|---|---|
| Multi-tensor (list) input | ✅ | ✅ | ✅ | ✅ (`batch_isend_irecv` / `reshard`) |
| On-the-wire dtype conversion | ✅ `fp32→bf16` | ✅ `fp32`↔`bf16` | — | — |
| General 3-D strided input | — | — | ✅ `strided_S`, `strided_H`, transposed | — |
| Reduction & scaling factors | — | ✅ `SUM`/`AVG`/`PREMUL_SUM` + pre/post mul | — | — |
| NVLS Hardware Multicast | ✅ `multimem.st` | ✅ `multimem.ld_reduce` | — | — |
| Hardware TMA (Hopper/Blackwell) | ✅ 1-D TMA Ring | ✅ 1-D TMA Ring | ✅ 3-D TMA (4-warp, 7-stage) | ✅ 1-D TMA + GPU GIN |
| True 0-SM (Copy-Engine + IB Verbs) | ✅ (+ CUDA Graph, `d2d_over_p2p`) | — | ✅ (+ CUDA Graph, `d2d_over_p2p`) | ✅ (one-sided CE + IB Verbs) |
| Arbitrary `p2p_domain_size` (incl. `1`) | ✅ | ✅ | ✅ | ✅ |

## Performance Benchmarks

Measured on **NVIDIA GB300 NVL72** trays (4× GB300 per tray, NV18 NVLink / MNNVL, 4× 800 Gb/s InfiniBand per tray), CUDA 13.5, PyTorch 2.15, NCCL 2.32.6 (`BF16`, algbw in **GB/s**, 10 warmup + 30 timed iterations, bit-exact / tolerance verified). SM counts are aligned to NCCL's CUPTI-profiled budgets (`32` SMs on `1×4` & `4×4 NVL16` vs NCCL `24–32` SMs; `16` SMs AG/SG & `32` SMs RS on `2×4 IB` vs NCCL `16` SMs; `16` SMs on `2×4` pure RDMA vs NCCL `8` SMs).

### 1. Pure Collective Microbenchmarks (PACE vs Pure NCCL, Contiguous BF16)

Comparison against raw NCCL collectives (`all_gather_into_tensor`, `reduce_scatter_tensor`, `all_to_all_single`, `batch_isend_irecv`) with **no** extra pre/post glue operations:

*Buffer allocation & automatic SM backend dispatch*: At `Comm::Connect()` time, single-node communicators without NVLS take the zero-overhead IPC path (`cudaMalloc` + `cudaIpcMemHandle`), while multi-node or NVLS-enabled communicators allocate CUDA VMM buffers (`ncclMemAlloc` + `ncclCommWindowRegister`). At launch time, **NVLS Multimem** is selected orthogonally to `kernel_backend` when `multimem_ptr` is available and enabled (`auto` for `nvl_local_ranks >= 8`, overridable via `PACE_{AG,RS}_MULTIMEM` / `PACE_DISABLE_MULTIMEM`), automatically falling back when `multimem_ptr == nullptr`. Otherwise, `kernel_backend="auto"` selects **TMA** (`sm_90`/`sm_100+` except `sm_120`, 16B-aligned) or **ThreadCopy**:
* **AG** *(auto)*: on Blackwell (`sm_100a`) single-node NVLink/MNNVL, auto-selects **TMA Multicast NVLS** (`<= 128 MiB` on `NVL16`) / **Overlapped-Post-Warp `v8.u32` Simple-Ring** (`> 128 MiB` on `NVL16` and `> 32 MiB` on `1×4`, with 1-hop Direct-Push TMA for `<= 32 MiB` on `1×4`); on multi-node NVL+IB, auto-selects hybrid **NVLS (`<= 128 MiB`) + Direct-Push TMA (`> 128 MiB`)**; on pure RDMA (`p2p=1`), auto-selects **1-hop Direct-Push (`<= 32 MiB`) + 1-WG Ring-TMA (`> 32 MiB`)**.
* **RS** *(auto)*: on Blackwell (`sm_100a`) single-node NVLink/MNNVL, auto-selects **NVLS Multimem (`<= 128 MiB` on `NVL16`) / Overlapped-Post-Warp `v8.u32` Simple-Ring (`> 128 MiB` on `NVL16` and `>= 16 MiB` on `1×4`)**; on `2×4` NVL+IB, auto-selects hybrid **multi-node NVLS (`<= 128 MiB`) + Ring-TMA (`> 128 MiB`)** with `THREAD`-sharing GIN; on pure RDMA (`p2p=1`), auto-selects **1-hop Direct-Push (`<= 32 MiB`) + 2-WG Direct-Thread `v8.u32` Ring (`> 32 MiB`)** with no-exit-ack pipelining.
* **SG** *(auto)*: auto-selects **3-D/1-D Asymmetric Bulk TMA** with host tensor-map caching, out-of-order peer polling, async GIN TX/RX post warps, zero-SMEM `v8.u32` concurrent self-copy, and GB300 L2-aware buffer sizing (`u=6, R=4` = `100.7 MiB` on `2×4 IB`, streaming evict-first `u=8, R=8` on Pure RDMA).
* **PP (`1F1B`)** *(auto)*: auto-selects **SM-TMA** on NVLink/MNNVL and **24-SM Split-TX/RX (48 GIN ctx) Lead-Chunk Peer-Ring SM-GIN** on IB/Pure RDMA.

| Topology | Collective | Backend | 16 MiB (PACE / NCCL) | 64 MiB (PACE / NCCL) | 256 MiB (PACE / NCCL) |
|---|---|---|---:|---:|---:|
| **4×4 NVL16 Hypernode**<br>(`16× GB300`, `32 SM` vs NCCL `24–32 SM`) | **AG** | **NVLS / Simple-Ring** *(auto)* | **339.9** / 127.3 (**267%**) | **516.7** / 483.8 (**107%**) | **676.3** / 661.3 (**102%**) |
| | **RS** | **NVLS / Simple-Ring** *(auto)* | **293.0** / 136.4 (**215%**) | **462.9** / 379.5 (**122%**) | **684.7** / 660.1 (**104%**) |
| | **SG** (`s0g1`) | **3-D / 1-D Bulk TMA** *(auto)* | **269.6** / 107.6 (**251%**) | **464.3** / 440.5 (**105%**) | **627.1** / 618.3 (**101%**) |
| | **PP** (`1F1B`) | **SM-TMA** *(dev)* | **325.8** / 44.2 (**738%**) | **456.0** / 88.0 (**518%**) | **500.3** / 343.2 (**146%**) |
| **1×4 NVLink**<br>(`4× GB300`, `32 SM` vs NCCL `32 SM`) | **AG** | **Direct-TMA / Simple-Ring** *(auto)* | **350.2** / 252.1 (**139%**) | **680.5** / 614.1 (**111%**) | **772.4** / 724.7 (**107%**) |
| | **RS** | **Simple-Ring** *(auto)* | **286.6** / 236.8 (**121%**) | **654.5** / 617.7 (**106%**) | **779.4** / 693.2 (**112%**) |
| | **SG** (`s0g1`) | **3-D TMA** *(auto)* | **318.0** / 166.6 (**191%**) | **543.7** / 535.3 (**102%**) | **704.8** / 642.7 (**110%**) |
| | **PP** (`1F1B`) | **SM-TMA** *(dev)* | **322.1** / 124.9 (**258%**) | **457.8** / 167.5 (**273%**) | **503.6** / 342.3 (**147%**) |
| **2×4 NVLink + IB RDMA**<br>(`8× GB300`, `16 SM` AG/SG, `32 SM` RS) | **AG** | **NVLS / Direct-TMA** *(auto)* | **203.4** / 157.8 (**129%**) | **325.9** / 293.5 (**111%**) | **424.5** / 379.0 (**112%**) |
| | **RS** | **NVLS / Ring-TMA** *(auto)* | **170.6** / 158.0 (**108%**) | **341.1** / 303.7 (**112%**) | **449.5** / 378.4 (**119%**) |
| | **SG** (`s0g1`) | **3-D / 1-D Bulk TMA** *(auto)* | **104.7** / 71.2 (**147%**) | **154.6** / 149.7 (**103%**) | **183.2** / 181.8 (**101%**) |
| | **PP** (`1F1B`) | **SM-GIN (24 SM, 48 ctx)** *(auto)* | **83.6** / 49.8 (**168%**) | **92.4** / 82.7 (**112%**) | **96.4** / 66.8 (**144%**) |
| **2×4 Pure RDMA**<br>(`p2p_domain_size=1` vs `NCCL_P2P_DISABLE=1`, `16 SM`) | **AG** | **Direct-Push / Ring-TMA** *(auto)* | **81.8** / 73.0 (**112%**) | **96.7** / 85.6 (**113%**) | **105.3** / 97.1 (**108%**) |
| | **RS** | **Direct-Push / 2-WG DT Ring** *(auto)* | **78.8** / 74.0 (**106%**) | **99.5** / 98.2 (**101%**) | **106.1** / 105.9 (**100%**) |
| | **SG** (`s0g1`) | **3-D / 1-D Bulk TMA** *(auto)* | **82.6** / 82.6 (**100%**) | 100.8 / 102.1 (99%) | **107.7** / 107.4 (**100%**) |
| | **PP** (`1F1B`) | **SM-GIN (24 SM, 48 ctx)** *(auto)* | **85.6** / 81.2 (**105%**) | **93.9** / 92.9 (**101%**) | **96.5** / 95.7 (**101%**) |

*(Note: on `1×4` GB300, pure NCCL's `NCCL_ALGO=NVLS` at `24 SM` measures `532.0` AG / `471.7` RS GB/s at 256 MiB while default NCCL selects `RING` at `32 SM`; PACE's tuned NVLS Multimem at `24–32 SM` reaches `514–599` AG / `532–582` RS GB/s. On dedicated communication streams where more SMs are available, increasing `num_sms=64` further lifts 256 MiB throughput to `636` AG / `625` RS / `629` SG on `4×4 NVL16` and `743` AG / `716` RS / `768` SG on `1×4`.)*

### 2. Real-Workload End-to-End Benchmarks (PACE Fused vs PyTorch + NCCL with Pre/Post Glue Ops)

In real LLM training workloads, PyTorch + NCCL requires extra memory passes before and/or after the collective (measured with pre-allocated staging buffers so allocator overhead is excluded from the baseline):

* **Ulysses-CP Forward (`s1g0`, QKV `strided_H` view)**: `copy_` out of `qkv[:, :H, :]` → `dist.all_to_all_single` → reshape vs fused `SGComm.scatter_gather(q_view, 1, 0)`.
* **Ulysses-CP Backward (`s0g1`)**: `dist.all_to_all_single` → `permute(1, 0, 2, 3).contiguous()` vs fused `SGComm.scatter_gather(x, 0, 1)`.
* **FSDP2 All-Gather (8-tensor `fp32→bf16` bucket)**: per-tensor cast+pack into flat `bf16` buffer → `dist.all_gather_into_tensor` → per-tensor unpack vs fused `AGComm.all_gather(fp32_list, out=bf16_list, input_dtype_mapping=(torch.float32, torch.bfloat16))`.
* **FSDP2 Reduce-Scatter (8-tensor `bf16→fp32` `AVG` + post-scale bucket, exact FP32 accumulation)**: per-tensor cast+pack to flat `fp32` buffer → `dist.reduce_scatter_tensor(AVG)` → `mul_(scale)` vs fused `RSComm.reduce_scatter(bf16_list, red_op=AVG, extra_post_mul=scale, out_dtype=torch.float32)`.

| Topology | Real Workload | 16 MiB (PACE / PyTorch+NCCL) | 64 MiB (PACE / PyTorch+NCCL) | 256 MiB (PACE / PyTorch+NCCL) |
|---|---|---:|---:|---:|
| **4×4 NVL16 Hypernode** (`32 SM`) | **Ulysses-CP Fwd** (`strided_H`) | **256.4** / 93.7 (**2.74×**) | **463.4** / 280.1 (**1.65×**) | **624.8** / 331.8 (**1.88×**) |
| | **Ulysses-CP Bwd** (`post-permute`) | **268.2** / 92.6 (**2.90×**) | **463.7** / 258.5 (**1.79×**) | **627.1** / 300.1 (**2.09×**) |
| | **FSDP2 AG** (8× `fp32→bf16`) | **265.3** / 44.3 (**5.98×**) | **392.4** / 189.9 (**2.07×**) | **583.0** / 326.1 (**1.79×**) |
| | **FSDP2 RS** (8× `bf16→fp32` AVG+scale) | **144.3** / 60.4 (**2.39×**) | **237.7** / 191.5 (**1.24×**) | **325.4** / 288.2 (**1.13×**) |
| **1×4 NVLink** (`32 SM`) | **Ulysses-CP Fwd** (`strided_H`) | **316.9** / 138.5 (**2.29×**) | **549.2** / 304.7 (**1.80×**) | **692.9** / 341.3 (**2.03×**) |
| | **Ulysses-CP Bwd** (`post-permute`) | **318.8** / 124.0 (**2.57×**) | **550.1** / 284.7 (**1.93×**) | **698.5** / 311.1 (**2.25×**) |
| | **FSDP2 AG** (8× `fp32→bf16`) | **190.0** / 49.8 (**3.82×**) | **433.2** / 189.8 (**2.28×**) | **546.8** / 329.4 (**1.66×**) |
| | **FSDP2 RS** (8× `bf16→fp32` AVG+scale) | **142.1** / 67.2 (**2.12×**) | **268.6** / 191.0 (**1.41×**) | **322.2** / 218.4 (**1.48×**) |
| **2×4 NVLink + IB RDMA** (`16–32 SM`) | **Ulysses-CP Fwd** (`strided_H`) | **106.2** / 76.4 (**1.39×**) | **154.7** / 123.9 (**1.25×**) | **183.4** / 145.2 (**1.26×**) |
| | **Ulysses-CP Bwd** (`post-permute`) | **104.6** / 78.3 (**1.34×**) | **155.0** / 120.4 (**1.29×**) | **182.9** / 139.1 (**1.31×**) |
| | **FSDP2 AG** (8× `fp32→bf16`) | **190.4** / 53.0 (**3.59×**) | **315.1** / 149.9 (**2.10×**) | **279.2** / 236.8 (**1.18×**) |
| | **FSDP2 RS** (8× `bf16→fp32` AVG+scale) | **112.4** / 55.1 (**2.04×**) | **196.3** / 124.4 (**1.58×**) | **252.8** / 149.7 (**1.69×**) |
| **2×4 Pure RDMA** (`p2p=1`, `16 SM`) | **Ulysses-CP Fwd** (`strided_H`) | **82.1** / 70.3 (**1.17×**) | **100.8** / 89.9 (**1.12×**) | **107.6** / 93.7 (**1.15×**) |
| | **Ulysses-CP Bwd** (`post-permute`) | **81.6** / 60.7 (**1.34×**) | **101.1** / 87.9 (**1.15×**) | **107.6** / 92.0 (**1.17×**) |
| | **FSDP2 AG** (8× `fp32→bf16`) | **59.6** / 47.8 (**1.25×**) | **80.4** / 70.9 (**1.13×**) | **105.5** / 83.9 (**1.26×**) |
| | **FSDP2 RS** (8× `bf16→fp32` AVG+scale) | **42.0** / 38.0 (**1.11×**) | **50.8** / 47.2 (**1.08×**) | **54.1** / 48.9 (**1.11×**) |

### 3. True 0-SM Multi-Node (`ib_verbs` vs `gin_cord`) & Peer Staging (`d2d_over_p2p`)

When `num_sms == 0`, AG and SG execute data movement via CUDA Copy Engines instead of SM-resident kernels so communication can overlap with full-SM compute (e.g., persistent GEMM / FlashAttention):

* **True 0-SM Multi-Node RDMA (`ib_verbs` Host Cord vs `gin_cord` 1-SM Kernel)**:
  * Single-domain (`n_lsa_teams == 1`) 0-SM AG/SG launch **0 GPU kernels**. Across multiple P2P domains (`n_lsa_teams > 1`), `PACE_ZERO_SM_RDMA_BACKEND` (highest priority) or `AGZeroSMConfig.rdma_backend` / `SGZeroSMConfig.rdma_backend` chooses between:
    * `"auto"` *(default)*: tries runtime `dlopen("libibverbs.so.1")` / `libmlx5` GPUDirect RDMA with an all-rank consensus check and runs a background CPU progress thread (`ZeroSmHostCord`, **0 GPU kernels**); automatically falls back to `"gin_cord"` if any rank lacks IB Verbs.
    * `"ib_verbs"`: forces the true 0-SM Host Cord (raises an error if unavailable).
    * `"gin_cord"`: forces the 1-SM GPU coordinator kernel (`pace_{ag,sg}_zero_sm_cord_kernel`).
  * Inspect the active backend at runtime via `comm.zero_sm_rdma_backend` (`"ib_verbs"`, `"gin_cord"`, or `"none"`).

  **GB300 `2×4 NVLink + IB` (64 MiB, BF16) — Idle vs Full-SM Compute Overlap (~20 ms full-SM kernel):**

  | Collective (`num_sms=0`) | Idle `gin_cord` / `ib_verbs` (GB/s) | Under Full-SM Compute: `gin_cord` → **`ib_verbs`** | Overlap Speedup | GPU Kernels (`gin_cord` / `ib_verbs`) |
  |---|---:|---:|---:|---|
  | **AG 0-SM** (64 MiB) | 269.2 / **277.3** | 20.304 ms → **`0.328 ms`** | **61.8×** | 1 / **0** |
  | **SG 0-SM** (64 MiB, `s0g1`) | **121.4** / 111.8 | 20.517 ms → **`0.910 ms`** | **22.6×** | 1 / **0** |

  *(Under `2×4` pure RDMA `p2p_domain_size=1`, multi-QP `ib_verbs` also outperforms `gin_cord` at idle: AG bcast 256 MiB **103.6** vs 95.6 GB/s = 106.8% NCCL; SG `s0g1` 16/64/256 MiB **63.5 / 84.1 / 89.6** vs 43.6 / 64.4 / 80.5 GB/s.)*

* **0-SM Peer Staging (`d2d_over_p2p`)**:
  * Even with 0 GPU kernels, local intra-GPU D2D copies can stall behind a saturated full-SM compute kernel, whereas NVLink P2P DMA continues making progress concurrently.
  * Setting `ag_zero_sm.d2d_over_p2p = True` or `sg_zero_sm.d2d_over_p2p = True` (default `False`; collective option that must match on every rank) stages local D2D copies through the next NVLink peer in the local LSA team using one private staging slot (`16 KiB × slot_unroll`) per rank. It is automatically ignored when `num_sms > 0` or `p2p_domain_size == 1`.
  * **Tradeoff**: Adds NVLink traffic and one staging slot per rank, which lowers **idle** throughput; keep it `False` unless overlapping 0-SM communication with heavy compute.

  **GB300 `1×4 NVLink` AG 0-SM (`d2d_over_p2p`: `False → True`, slowest-rank median latency):**

  | AG 0-SM Configuration | Idle (`off → on`) | Under ~20 ms Full-SM Compute (`off → on`) | Overlap Speedup |
  |---|---:|---:|---:|
  | 64 MiB/rank (256 MiB out), Direct (`u=8192`) | 0.457 → 0.830 ms | 21.472 → **`1.742 ms`** | **12.3×** |
  | 64 MiB/rank (256 MiB out), Cached Graph (`u=256`) | 1.170 → 1.430 ms | 21.144 → **`1.451 ms`** | **14.6×** |
  | 1 GiB/rank (4 GiB out), Direct (`u=1024, R=4`) | 7.978 → 11.812 ms | 28.077 → **`11.832 ms`** (272.2 vs 114.7 GB/s busbw) | **2.37×** |

## Software Prerequisites

* **Python** ≥ 3.12, **PyTorch** ≥ 2.10
* **C++20 host compiler** (GCC ≥ 11 or Clang ≥ 15)
* **CUDA Toolkit** ≥ 12.4 (`nvcc` available on `PATH` or via `PACE_JIT_NVCC_COMPILER` for runtime DeepJIT compilation; CUDA ≥ 12.9 recommended for Blackwell `sm_100a`/`sm_103a`)
* **NCCL** ≥ 2.30 with GIN device API (**NCCL ≥ 2.31** recommended for `NCCL_GIN_CONNECTION_FULL` GPU-side `PPComm` RDMA and LSA Multimem)
* *(Optional)* `rdma-core` (`libibverbs`, `libmlx5`) for true 0-SM multi-node Host IB Verbs GPUDirect RDMA (loaded via `dlopen` at runtime; falls back cleanly to NCCL GIN if unavailable)

## Build

`pace_cpp` is a pure **C++20** PyTorch host extension with **zero AOT `.cu` files**. No `TORCH_CUDA_ARCH_LIST` is required — device kernels under `pace/include/pace_jit/` are compiled on first use for the exact active GPU architecture and cached on disk.

```bash
# Using system NCCL (>= 2.30 with GIN):
pip install --no-build-isolation .          # or: python setup.py build_ext --inplace

# Or linking a custom NCCL install statically into pace_cpp:
NCCL_DIR=/path/to/nccl-install \
python setup.py build_ext --inplace         # or: python setup.py bdist_wheel
```

### Build-Time Environment Variables (`setup.py`)

| Variable | Default | Effect |
|---|---|---|
| `NCCL_DIR` | system NCCL | Path to an NCCL install containing `include/` and `lib/libnccl_static.a`. When set, `libnccl_static.a` is linked with `-Wl,--exclude-libs,ALL` so PACE resolves against the exact NCCL it was built with. |
| `PACE_TIMEOUT_DEBUG` | `1` (on) | Enables kernel-side spinloop timeout diagnostics. |
| `PACE_ARRIVAL_DEBUG` | `0` (off) | Enables opt-in kernel-entry arrival beacons for multi-node hang triage. |
| `PACE_FAST_DEBUG` | `0` (off) | Uses shorter timeout thresholds for fast hang triage. |

### Runtime Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `PACE_JIT_CACHE_DIR` | `~/.cache/deep_jit` (or temp) | On-disk CUBIN cache directory (shared across runs; safe for multi-rank concurrent access). |
| `PACE_JIT_NVCC_COMPILER` | `nvcc` on `PATH` | Explicit path to `nvcc` for runtime DeepJIT compilation. |
| `PACE_JIT_COMPILE_THREADS` | CPU count | Parallel JIT worker threads. |
| `PACE_JIT_DEBUG` | `0` | Verbose JIT logging, `-lineinfo`, `ptxas -v`, and PTX/SASS dump. |
| `PACE_JIT_PTXAS_VERBOSE` | `0` | Print `ptxas` register/smem usage for compiled kernels. |
| `PACE_KERNEL_BACKEND` | `auto` | Overrides `CommConfig.kernel_backend`: `auto` (`tma` on `sm_90`/`sm_100+` except `sm_120`, `thread` otherwise), `tma`, or `thread`. |
| `PACE_P2P_DOMAIN_SIZE` | `0` (auto) | Overrides effective P2P/LSA domain size when `CommConfig.p2p_domain_size == 0` (e.g. `1` forces pure RDMA; `4` or `8` partitions an MNNVL rack). |
| `PACE_ZERO_SM_RDMA_BACKEND` | `auto` | Multi-node 0-SM RDMA transport for AG & SG: `auto` (prefers `ib_verbs` if available, else `gin_cord`), `ib_verbs`, or `gin_cord`. |
| `PACE_PP_SM_INTER_BACKEND` | `auto` | Inter-domain RDMA backend for SM-mode `PPComm`: `auto` (prefers GPU-side `gin`, falls back to `ib_verbs`), `gin`, or `ib_verbs`. |
| `PACE_PP_GIN_SMS` | `min(num_sms, 16)` | Caps active GIN QP count for SM-mode `PPComm` inter-domain RDMA. |
| `PACE_DISABLE_MULTIMEM` | `0` | Set to `1` to disable NVLS LSA multimem allocation/kernels (`PACE_AG_MULTIMEM` / `PACE_RS_MULTIMEM` control per-collective opt-out). |
| `PACE_IB_HCA` / `PACE_IB_GID_INDEX` | falls back to `NCCL_IB_*` | IB/RoCE HCA filter and GID index for the Host IB Verbs transport (also honors `PACE_IB_QPS_PER_PEER`, `PACE_IB_DATA_DIRECT`). |

## Configuration & API Reference

### `CommConfig` (`pace.utils`, re-exported from `pace`, `pace.ag`, `pace.rs`, `pace.sg`, `pace.pp`)

Every collective accepts a single `CommConfig` dataclass (fields not applicable to a given collective are ignored):

| Field | Default | Applies to | Effect |
|---|---|---|---|
| `slot_unroll` | `16` | All | Staging slot size in units of `16 KiB` (`1024 × float4`). |
| `nvl_ring_size` | `4` | All | Intra-domain NVLink/P2P staging ring depth. |
| `rdma_ring_size` | `4` | All | Inter-domain RDMA staging ring depth. |
| `num_sms` | `32` | All | SM-resident kernel grid size. `0` selects the 0-SM (Copy-Engine + Host IB Verbs) path on AG/SG/PP. |
| `kernel_backend` | `"auto"` | All (SM mode) | `"auto"`, `"tma"`, or `"thread"`. |
| `p2p_domain_size` | `0` | All | `0` = auto-detect from NCCL LSA team; positive integer overrides the logical P2P domain size (e.g. `1` = pure RDMA). |
| `use_wg` | `False` | RS | Prefer warp-group primitives for small messages. |
| `ag_zero_sm` | `AGZeroSMConfig()` | AG | Knobs for `num_sms == 0` AG (detailed below). |
| `sg_zero_sm` | `SGZeroSMConfig()` | SG | Knobs for `num_sms == 0` SG (detailed below). |

#### `AGZeroSMConfig` / `SGZeroSMConfig` (`pace.utils`, re-exported from `pace`)

| Field | Default | Applies to | Effect |
|---|---|---|---|
| `rdma_backend` | `"auto"` | AG / SG | Multi-node 0-SM RDMA coordinator: `"auto"` (prefers true 0-SM `ib_verbs` Host Cord, falls back to 1-SM `gin_cord`), `"ib_verbs"`, or `"gin_cord"`. Overridden by `PACE_ZERO_SM_RDMA_BACKEND`. |
| `d2d_over_p2p` | `False` | AG / SG | Collective flag (must match across ranks). Stages local D2D copies via the next NVLink peer in the local LSA team (costs 1 extra `16 KiB × slot_unroll` slot/rank) so 0-SM copies overlap with full-SM compute without D2D stalling. Ignored when `p2p_domain_size == 1`. |
| `use_ring` | `True` | AG | Inter-node RDMA schedule: ring-forward to next rail peer (`True`) vs broadcast to every other node's rail peer (`False`). |
| `use_graph` | `False` | AG / SG | Capture the 0-SM copy schedule into a cached CUDA graph (`False` = direct stream submission). |
| `force_graph_capture` | `False` | AG / SG | Debug: re-capture + re-instantiate the CUDA graph every call instead of reusing the cache. |
| `min_graph_nodes` | `32` | AG / SG | Minimum estimated graph-node count before graph mode activates (tiny ops stay on direct submission). |

```python
from pace import AGZeroSMConfig
from pace.ag import AGComm

# True 0-SM multi-node AG with peer staging for compute-overlapped workloads:
cfg = AGComm.get_recommended_config(num_local_ranks, world_size, num_sms=0)
cfg.ag_zero_sm = AGZeroSMConfig(
    rdma_backend="auto",   # "ib_verbs" (0 GPU kernels) if available, else "gin_cord" (1 SM)
    d2d_over_p2p=True,     # opt-in peer staging when overlapping with full-SM compute
    use_graph=True,
)
ag = AGComm(group, num_local_ranks, config=cfg)
print("active 0-SM RDMA backend:", ag.zero_sm_rdma_backend)
```

All four communicators inherit from `BaseComm` and expose:
* `get_recommended_config(num_local_ranks, num_ranks, ...)` — topology- and GPU-aware recommended `CommConfig` (used automatically when `config=None`).
* Inspection properties: `p2p_domain_size`, `num_p2p_domains`, `nccl_lsa_team_size`, `get_stream()`, `capture()`, `destroy()`.

### Collective APIs

#### 0. Unified `PaceComm` (`pace`)
```python
from pace import PaceComm, PaceCap
from pace.pp import P2POp

# Select any non-empty subset of {"ag", "rs", "sg", "pp"} or PaceCap flags.
# Shares ONE data buffer (max across enabled caps, saving 55%–67% HBM),
# ONE ncclComm / ncclWindow_t / multimem_ptr / ncclDevComm, and disjoint signal arenas.
comm = PaceComm(
    group,
    num_local_ranks,
    capabilities=PaceCap.ALL,   # or ("ag", "rs"), ("sg", "pp"), PaceCap.AG | PaceCap.RS
    # Optional per-capability CommConfig overrides (defaults match standalone recommended configs):
    # ag_config=..., rs_config=..., sg_config=..., pp_config=...
)

out_ag, _ = comm.all_gather(param_shard)
# Switching collective (AG -> RS -> SG) automatically drains any no-exit-ack state
# and runs a GPU-stream-resident cross-rank barrier before reusing the shared data buffer.
out_rs, _ = comm.reduce_scatter(grad_full, red_op=dist.ReduceOp.AVG, out_dtype=torch.bfloat16)
out_sg, _ = comm.scatter_gather(qkv, scatter_dim=0, gather_dim=1)

# Explicit GPU barrier (also avoids double-barrier before the next collective or before PP P2P):
comm.barrier()  # 6.5 us (1x4 NVL), 22.4 us (2x4 IB), 48.8 us (2x4 Pure RDMA)
comm.batch_isend_irecv([P2POp("send", act, next_rank), P2POp("recv", recv_buf, prev_rank)])
```
Inspection properties: `capabilities`, `has_capability(cap)`, `shared_buffer_bytes`, `signal_arena_bytes`, `total_shared_memory_bytes`, `cap_buffer_bytes(cap)`, `barrier_count`, `active_capability`, `ag_num_sms`/`rs_num_sms`/`sg_num_sms`/`pp_num_sms`, `p2p_domain_size`, `gin_ctx_count`. Disabled capabilities raise `RuntimeError` immediately.

#### 1. `AGComm` (`pace.ag`)
```python
from pace.ag import AGComm

ag = AGComm(group, num_local_ranks)  # or pass config=AGComm.get_recommended_config(..., num_sms=32)
out, evt = ag.all_gather(
    tensors,                                         # Tensor or List[Tensor] (contiguous)
    out=out_tensors,                                 # optional pre-allocated Tensor or List[Tensor]
    input_dtype_mapping=(torch.float32, torch.bfloat16),  # optional wire cast (num_sms > 0)
    previous_event=None,
    async_finish=False,
)
```
Helpers: `get_split_tensors(tensors, output)`, `get_gathered_tensors(tensors, output)`, `get_comm_slots(tensors)`, `zero_sm_rdma_backend`.

#### 2. `RSComm` (`pace.rs`)
```python
from pace.rs import RSComm

rs = RSComm(group, num_local_ranks)
out, evt = rs.reduce_scatter(
    grads,                                           # Tensor or List[Tensor] (contiguous)
    red_op=dist.ReduceOp.AVG,                        # SUM, AVG, or PREMUL_SUM
    extra_mul=1.0,                                   # pre-reduction scalar
    extra_post_mul=0.5,                              # post-reduction scalar
    out_dtype=torch.float32,                         # torch.float32 (default) or torch.bfloat16
    out=None,                                        # optional 1-D pre-allocated output tensor
    previous_event=None,
    async_finish=False,
)
```
Helpers: `out_numel_alignment()`, `get_split_tensors(tensors, output, tight=False)`, `get_call_times(tensors)`.

#### 3. `SGComm` (`pace.sg`)
```python
from pace.sg import SGComm

sg = SGComm(group, num_local_ranks)
# Accepts contiguous OR any 16B-aligned 3-D (S, H, D) strided view (strided_S, strided_H, transposed)
q_slice = qkv[:, :, 0, :]                            # non-contiguous strided_H view, zero copy-in!
out, evt = sg.scatter_gather(
    q_slice,                                         # Tensor or List[Tensor], shaped (S, H, D)
    scatter_dim=0, gather_dim=1,                     # (0, 1) forward or (1, 0) backward
    out=None,                                        # optional pre-allocated output Tensor(s)
    previous_event=None,
    async_finish=False,
)
```
Helpers: `get_split_tensors(tensors, output)`, `get_comm_slots(tensors)`, `is_ring_mode()`, `zero_sm_rdma_backend`.

#### 4. `PPComm` & RL Weight Resharding (`pace.pp`)
```python
from pace.pp import (
    PPComm, P2POp, ParallelStrategy, ParamReshardSpec, Shard, Replicate, LoadBalanceMode
)

# 0-SM (default) or SM-resident (num_sms=64) true one-sided P2P communicator
pp = PPComm(group, num_local_ranks, config=PPComm.get_recommended_config(num_local_ranks, world_size, num_sms=64))

# One-sided send / recv or deadlock-free 1F1B batch
pp.send(send_t, dst=next_rank)                       # completes immediately if data fits in ring buffer
pp.recv(recv_t, src=prev_rank)
evt = pp.batch_isend_irecv(
    [P2POp("send", send_t, next_rank), P2POp("recv", recv_t, prev_rank)],
    async_op=True,
)
evt.current_stream_wait()

# Cross-parallelism RL weight resharding (e.g., Train(PP=2, FSDP=2, TP=2) -> Infer(TP=4, DP=2))
train_mesh = ParallelStrategy(pp=2, fsdp=2, tp=2, ranks=list(range(8)))
infer_mesh = ParallelStrategy(dp=2, tp=4, ranks=list(range(8, 16)))
specs = [
    ParamReshardSpec(
        name="layer0.w_qkv",
        global_shape=(8192, 4096),
        dtype=torch.bfloat16,
        src_placements={"fsdp": Shard(0), "tp": Shard(0)},
        dst_placements={"dp": Replicate(), "tp": Shard(0)},
        src_pp_stage=0,
    ),
]
plan = pp.plan_reshard(specs, train_mesh, infer_mesh, load_balance=LoadBalanceMode.NODE_AWARE)
pp.reshard(plan, send_tensors=train_weights, recv_tensors=infer_weights)
```
Inspection properties on `PPComm`: `num_sms`, `kernel_backend_name`, `inter_backend_name()`, `intra_buffer_bytes`, `inter_buffer_bytes`, `is_p2p_peer(peer)`.

## Usage & Tests

Minimal correctness and performance test harnesses live under [`test/`](test/):

```bash
# Single-node GPU tests (set --num-processes to your local GPU count):
python test/test_ag.py --num-processes 4 --seq-len 1048576
python test/test_rs.py --num-processes 4 --num-sms 32 --seq-len 1048576
python test/test_sg.py --num-processes 4 --num-sms 32
python test/test_sg.py --num-processes 4 --num-sms 32 --strided   # + strided-S / strided-H (QKV-view) inputs

# PPComm + RL weight resharding host-side verification (runs without GPUs):
python test/test_pp.py
```

For multi-node runs, launch one process per GPU with `torchrun` or set `MASTER_ADDR`, `MASTER_PORT`, `WORLD_SIZE`, and `RANK` (see [`test/utils.py`](test/utils.py) `init_dist`).

## License & Third-Party Notices

PACE is licensed under the **Apache License, Version 2.0** (see [`../../LICENSE.txt`](../../LICENSE.txt)).
Third-party software (including the vendored MIT-licensed DeepJIT CUDA header subset) is documented in [`ThirdPartyNotices.txt`](ThirdPartyNotices.txt).
