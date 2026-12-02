# PACE 0-SM AllGather peer-staging experiments

This directory contains the personal fork's test and measurement material. PACE does not import it or use it to build the operator.

## Using the option

With a process group `group` and `local_size` ranks per local team, set the same option on **every rank before constructing** `AGComm`:

```python
from pace.ag import AGComm

cfg = AGComm.get_recommended_config(local_size, group.size(), num_sms=0)
cfg.ag_zero_sm.d2d_over_p2p = True  # default: False
comm = AGComm(group, local_size, config=cfg)
```

Each rank stages local copies via its next peer, wrapping within its local LSA team. It lends its predecessor one private slot (`16 KiB × slot_unroll`); copies already crossing GPUs are unchanged. A one-rank local team or a nonzero `num_sms` uses no staging slot. The extra NVLink traffic can lower idle throughput even when staging improves overlap with compute.

## Experiments

- [Measurements and reproduction commands](d2d-over-p2p.md): correctness, ring reuse, graph replay, compute and D2H overlap. The [benchmark](bench_ag_d2d_over_p2p.py) uses the adjacent [SM load generator](sm_load.py).
- [Native AG runner](native/ag.py) and [its helper](native/utils.py): the tested variant of PACE's FP32 harness, including `--d2d-over-p2p` for multi-LSA checks. The upstream tests remain unmodified.
- [Idle trace analysis](idle-ag-trace.md): four-rank Nsight capture, GPU time breakdown and NVLink traffic, with the [capture workload](idle_ag_trace/probe.py) and [offline analyzer](idle_ag_trace/analyze_trace.py).

## Preparing an upstream squash

From a clean checkout at the repository root, create a **new** branch from the intended NCCL base. For example, with up-to-date `origin/master` and `personal/dev/pace`:

```bash
git switch -c upstream/pace-d2d origin/master
git merge --squash personal/dev/pace
git restore --source=HEAD --staged --worktree -- contrib/pace/experiments/d2d_over_p2p
git diff --cached --name-only
git diff --cached --check
git commit -s -m "Add peer staging to PACE 0-SM AllGather"
```

The restore removes the experiment directory from the staged change and the working tree on the **new branch**; it leaves the personal branch intact. At baseline `351f33fd`, only the operator and its configuration/bindings under `contrib/pace/{csrc,pace}` should remain in the staged diff.
