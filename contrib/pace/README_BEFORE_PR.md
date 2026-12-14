# README_BEFORE_PR — Checklist Before Opening an Upstream NCCL PR

This file lives on the working branch (`dev/pace`) to track intermediate development artifacts that **must not** appear in the final PR to `NVIDIA/nccl`.

Keep `dev/pace` as the full development history (with experiments, benchmarks, and wave host checks intact). When preparing the upstream PR, **cut a fresh PR branch from `dev/pace`, remove all intermediate files listed below, update `README.md`, and squash into clean `Signed-off-by` commit(s)**.

---

## 1. Files / Directories to REMOVE on the PR Branch

Do **not** include any of the following in the upstream PR:

1. **All `PPComm` / RL Weight Resharding code (dev-only feature — DO NOT include in upstream `NVIDIA/nccl` PRs)**:
   *(As of now, `PPComm` and its RL weight resharding planner remain strictly `dev/pace`-only features to keep `contrib/pace` focused on AG/RS/SG collectives and avoid scope overlap with `NVIDIA/nccl-extensions/nccl_m2n`.)*
   - Remove directories / files:
     - `contrib/pace/csrc/collective/pp/` (`ppcomm.*`, `pp_ib_backend.*`, `pp_sm.*`)
     - `contrib/pace/pace/pp/` (`__init__.py`, `ppcomm.py`, `reshard.py`)
     - `contrib/pace/pace/include/pace_jit/pp/` (`pp_common.cuh`, `pp_tma_kernel.cuh`, `pp_thread_kernel.cuh`)
     - `contrib/pace/test/test_pp.py`
   - Strip `PPComm` / `reshard` bindings, build entries, exports, and docs from shared files:
     - `contrib/pace/csrc/bindings.cpp` (remove `ppcomm.hpp` include & `PPComm` class binding)
     - `contrib/pace/setup.py` (remove `csrc/collective/pp/*.cpp` from `sources` & `'pace.pp'` from `packages`)
     - `contrib/pace/pace/__init__.py` (remove `pp` / `PPComm` / `reshard` exports)
     - `contrib/pace/pace/utils.py`, `contrib/pace/csrc/runtime/{commoncomm.cpp,ib_verbs_transport.hpp}` (remove `PPComm` comments/doc references)
     - `contrib/pace/README.md` (remove `PPComm` / RL resharding sections, PP benchmark rows, `PACE_PP_*` env vars, and `test_pp.py`)
2. **All experimental / intermediate files under `contrib/pace/experiments/`**:
   - `contrib/pace/experiments/d2d_over_p2p/` (benchmarks, trace scripts, `sm_load.py`, markdown notes, native AG prototype)
   - `contrib/pace/experiments/jit_perf/` (`test_wave1_host.py`, `test_wave2_{ag,rs,sg}_host.py`)
   - `contrib/pace/experiments/p2p_override/` (`test_p2p_override.py`, `test_p2p_override_gpu.py`, `bench_p2p1_vs_nccl.py`)
   - `contrib/pace/experiments/true_0sm/` (`test_true_0sm_host.py`, `test_pp_onesided_host.py`, `test_host_cord_logic.cpp`, `bench_t123_multinode.py`)
   - `contrib/pace/experiments/anytopo_tma/` (`test_sg_anytopo_host.py`, `test_ag_rs_anytopo_host.py`, `test_pp_sm_host.py`, `bench_anytopo_and_ppsm.py`)
   - Any other future directories added under `contrib/pace/experiments/`
3. **This reminder file itself**:
   - `contrib/pace/README_BEFORE_PR.md`
4. **Dead legacy AOT device headers no longer included after DeepJIT migration** (verify with `git grep` before deleting):
   - `contrib/pace/csrc/device/comm.cuh`
   - `contrib/pace/csrc/device/launch.cuh`
   - `contrib/pace/csrc/device/mem.cuh`
   *(Note: `csrc/device/common.cuh`, `csrc/device/configs.cuh`, `csrc/device/sync.cuh`, and `csrc/device/sync.cpp` ARE still used by host `.cpp` files — keep them!)*
5. **Any stray local build/cache artifacts** (must never be tracked):
   - `contrib/pace/build/`, `*.so`, `*.egg-info`, `__pycache__/`, `.dj/`, `jit_cache/`

---

## 2. Files to KEEP in the Upstream PR (Minimal Core AG/RS/SG + Minimal Tests)

Only the core PACE AG/RS/SG implementation, its vendored DeepJIT headers + notices, packaging, docs, and minimal tests under `test/`:

- **Core C++20 host extension & DeepJIT runtime**:
  - `contrib/pace/csrc/bindings.cpp` (AG / RS / SG only — no `PPComm`)
  - `contrib/pace/csrc/jit/{pace_jit.hpp,pace_jit.cpp}`
  - `contrib/pace/csrc/third_party/deep_jit/` (CUDA-only header subset + `LICENSE`)
  - `contrib/pace/csrc/collective/{ag,rs,sg}/*` (exclude `pp/`)
  - `contrib/pace/csrc/device/{common.cuh,configs.cuh,sync.cuh,sync.cpp}`
  - `contrib/pace/csrc/runtime/{commoncomm.cpp,gincomm.hpp,ib_verbs_transport.*,zero_sm_host_cord.*}`
  - `contrib/pace/csrc/services/{event.*,nccl_comm_cache.*}`
  - `contrib/pace/csrc/util/{error.hpp,math.hpp}`
- **Python package & JIT device headers**:
  - `contrib/pace/pace/{__init__.py,utils.py}` (AG / RS / SG only)
  - `contrib/pace/pace/{ag,rs,sg}/*` (exclude `pp/`)
  - `contrib/pace/pace/include/pace_jit/**` (all `.cuh` headers excluding `pp/` — strictly `#include <...>` only)
- **Packaging, docs, and license notices**:
  - `contrib/pace/setup.py`, `contrib/pace/pyproject.toml`, `contrib/pace/.gitignore`
  - `contrib/pace/README.md` (document AG / RS / SG only: pure C++20 DeepJIT build, `PACE_JIT_*` env vars, `kernel_backend` auto TMA/ThreadCopy split, NVLS Multimem, 4-warp 3-D TMA SG, `d2d_over_p2p` on AG & SG 0SM, true-0SM host IB Verbs backend `PACE_ZERO_SM_RDMA_BACKEND`, `p2p_domain_size` / `PACE_P2P_DOMAIN_SIZE` override, and benchmarks — do NOT document `PPComm` or RL resharding)
  - `contrib/pace/ThirdPartyNotices.txt`
- **Minimal test set under `contrib/pace/test/`**:
  - `contrib/pace/test/{test_ag.py,test_rs.py,test_sg.py,utils.py}` (exclude `test_pp.py`)

---

## 3. Recommended PR Branch & Squash Workflow

```bash
# 1. Cut a fresh PR branch from dev/pace (do not rewrite dev/pace)
git checkout -b pr/pace-v0.2.0 dev/pace

# 2. Remove dev-only PPComm/reshard files, intermediate/experimental files, dead legacy device headers, and this file
git rm -r contrib/pace/csrc/collective/pp \
          contrib/pace/pace/pp \
          contrib/pace/pace/include/pace_jit/pp \
          contrib/pace/test/test_pp.py
git rm -r contrib/pace/experiments
git rm contrib/pace/README_BEFORE_PR.md
git rm contrib/pace/csrc/device/comm.cuh \
       contrib/pace/csrc/device/launch.cuh \
       contrib/pace/csrc/device/mem.cuh

# 3. Strip PPComm references from bindings.cpp, setup.py, pace/__init__.py, pace/utils.py,
#    runtime comments, and contrib/pace/README.md, then verify zero PP refs, zero files
#    outside contrib/pace/, and zero .cu files remain:
git grep -E 'PPComm|ppcomm|pace\.pp|reshard|PACE_PP_' contrib/pace/ || true
git diff --name-only origin/master...HEAD | grep -v '^contrib/pace/' || true
find contrib/pace -name '*.cu'

# 4. Rebuild cleanly (0 warnings) and run minimal smoke tests under contrib/pace/test/:
#    test_ag.py, test_rs.py, test_sg.py, test_sg.py --strided

# 5. Squash onto origin/master with Signed-off-by (required by CONTRIBUTING.md)
git reset --soft origin/master
git commit -s -m "Update PACE (contrib/pace) to v0.2.0: DeepJIT, TMA/NVLS Multimem, 3D-TMA SG & true 0-SM IB Verbs"
```

---

## 4. `contrib/README.md` Compliance Pre-Flight Check

- [ ] **No dev-only `PPComm` / `reshard`**: `git grep -E 'PPComm|ppcomm|pace\.pp|reshard|PACE_PP_' contrib/pace/` returns 0 matches.
- [ ] **Self-contained**: all changes strictly inside `contrib/pace/` (zero diff in `src/` or elsewhere).
- [ ] **License & ThirdPartyNotices**: `contrib/pace/ThirdPartyNotices.txt` present and up to date (DeepJIT MIT + build deps; no unused `-lnuma`).
- [ ] **No internal NCCL deps**: only public `nccl.h` / `nccl_device.h` / `nccl_device/*.h` headers used (and portable `gin.readSignal`, no GDAKI struct casts).
- [ ] **Clean build without warnings**: `python setup.py build_ext --inplace` compiles cleanly with C++20.
- [ ] **Signed-off-by**: every squashed commit on the PR branch carries a DCO `Signed-off-by:` trailer.
