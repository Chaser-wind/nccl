"""Compare both real PACE 0-SM AG routes on one NVLink/P2P-connected host.

From this experiment directory, with PACE importable:
  torchrun --standalone --nproc-per-node=4 bench_ag_d2d_over_p2p.py --mib 64 --out ag.jsonl
  torchrun --standalone --nproc-per-node=1 bench_ag_d2d_over_p2p.py --check-only

Correctness always covers direct submission AND repeated, cache-eligible graph
launches. To independently verify hits (there is no public hit counter), profile
--check-only with nsys profile -t cuda,nvtx: replays should launch without capture
or instantiation. --graph selects cached instead of direct AG for *timing*.

One sample = one isolated, warmed AG, with an untimed CPU/Gloo barrier and
preallocated buffers. ag_ms is host call through GPU completion (NOT enqueue
time); ag_event_ms is its caller-stream event span including launch gaps. Each
sample takes the slowest rank before the median across samples. D2H_GBps uses
pinned copy bytes / D2H stream time, slowest rank, decimal GB/s. Overlap is
intersection of local stream intervals, not proof of hardware simultaneity.
d2h submits D2H first; d2h_after_ag reverses the order. Check both overlap
fractions; copies outside the AG window dilute D2H contention.
Adjust --d2h-mib/--d2h-copies to match the AG time. The SM co-runner fills
all resident thread slots with FP32 arithmetic (not necessarily peak FLOPs).
sm_covered_ag_frac and ag_tail_after_sm_ms distinguish full-window pressure
from AG finishing after this bounded kernel exits (possible starvation).
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
from pace.ag import AGComm, CommConfig


MIB = 1 << 20


def pair(unroll, ring, graph):
    group = dist.group.WORLD
    cfg = CommConfig(num_sms=0, slot_unroll=unroll, nvl_ring_size=ring, rdma_ring_size=ring)
    if cfg.ag_zero_sm.d2d_over_p2p is not False:
        raise AssertionError('Expected default d2d_over_p2p=False')
    cfg.ag_zero_sm.use_graph = graph
    cfg.ag_zero_sm.min_graph_nodes = 1
    cfg.ag_zero_sm.force_graph_capture = False
    comms = []
    for on in (False, True):
        cfg.ag_zero_sm.d2d_over_p2p = on
        comms.append(AGComm(group, num_local_ranks=group.size(), config=cfg))
    sizes = [c.runtime.get_shared_memory_bytes() for c in comms]
    extra = unroll * 16 * 1024 if group.size() > 1 else 0
    if sizes[1] - sizes[0] != extra:
        raise AssertionError(f'staging bytes off/on = {sizes}; expected delta {extra}')
    return comms


def destroy(comms):
    # Every peer must stop reading before any IPC allocation is unmapped.
    torch.cuda.synchronize()
    dist.barrier()
    for comm in comms:
        comm.destroy()
    dist.barrier()


def check(graph, emit):
    rank, world = dist.get_rank(), dist.get_world_size()
    slot = 16 * 1024
    lengths = [slot + 3, 37, 3 * slot - 11]  # 5 slots: wraps R=2 *and* shifts next base slot
    comms = pair(1, 2, graph)
    def arena(scale):
        return [torch.empty(n * scale + 2, device='cuda', dtype=torch.uint8) for n in lengths]
    inputs, outputs = [arena(1) for _ in range(2)], [arena(world) for _ in range(2)]
    # High bits matter too: a simple uint8 ramp would repeat at each 16 KiB slot.
    ramps = [torch.arange(n, device='cuda', dtype=torch.int32) for n in lengths]
    ramps = [p ^ (p >> 8) ^ (p >> 16) for p in ramps]
    for on, comm in enumerate(comms):
        for i, (src, dst) in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
            # All backing allocations stay live; one-byte offsets test unaligned pointers too.
            xs = [t[1:-1] for t in inputs[src]]
            ys = [t[1:-1] for t in outputs[dst]]
            for j, x in enumerate(xs):
                x.copy_((ramps[j] + 37 * rank + 47 * j + 59 * i).to(torch.uint8))
                outputs[dst][j].fill_(213)
            assert comm.get_comm_slots(xs) == 5
            label = f'pace-check/{"graph" if graph else "direct"}/{"on" if on else "off"}'
            with torch.cuda.nvtx.range(f'{label}/{"replay-" + str(i) if i else "first"}'):
                result, _ = comm.all_gather(xs, out=ys)
                torch.cuda.current_stream().synchronize()
            assert result is ys
            for j, y in enumerate(ys):
                want = torch.cat([(ramps[j] + 37 * peer + 47 * j + 59 * i).to(torch.uint8)
                                  for peer in range(world)])
                if not torch.equal(y, want) or not torch.all(outputs[dst][j][[0, -1]] == 213):
                    raise AssertionError(f'{label} rank={rank} iteration={i} tensor={j}: payload/guard mismatch')
    dist.barrier()
    emit(dict(check='passed', graph=graph, world=world, slots_per_call=5, calls_per_route=4,
              staging_bytes_off_on=[c.runtime.get_shared_memory_bytes() for c in comms]))
    destroy(comms)


def sample(comm, mode, x, y, d2h_graph, d2h_bytes, sm, sm_ms, side, events):
    a, z, b, e = events  # AG start/end; side-work start/end (same GPU clock)
    ag = mode != 'd2h_only'
    aux = mode != 'idle'
    ag_first = mode == 'd2h_after_ag'
    dist.barrier()  # no CUDA/NCCL barrier work racing with the measurements

    def launch_side():
        with torch.cuda.stream(side):
            if mode == 'sm_busy':
                sm.launch(side, sm_ms, b)
            else:
                b.record()
                d2h_graph.replay()
            e.record()

    if aux and not ag_first:
        launch_side()
    row = {}
    if ag:
        # Separate non-blocking streams; no artificial wait to create overlap.
        # async_finish=False makes PACE join its copy stream to the caller stream.
        if mode == 'sm_busy':
            # An event record on the AG stream can itself be delayed by a fully
            # resident kernel. Keep this host-side observation in addition to
            # the GPU window so launch starvation is not mistaken for host skew.
            row['sm_inflight_at_host_start'] = int(not e.query())
        elif mode == 'd2h':
            row['d2h_inflight_at_host_start'] = int(not e.query())
        a.record()
        begin = time.perf_counter_ns()
        comm.all_gather(x, out=y)
        z.record()
        if ag_first:
            launch_side()
        z.synchronize()
        # AG-first includes host time to submit the side graph; use the event
        # span when comparing GPU completion times for that launch order.
        row['ag_ms'] = (time.perf_counter_ns() - begin) / 1e6
        row['ag_event_ms'] = a.elapsed_time(z)
    if aux:
        e.synchronize()  # also gates reuse/read of the pinned/SM buffers and events
        side_ms = b.elapsed_time(e)
        if ag:
            ag_start, ag_end = b.elapsed_time(a), b.elapsed_time(z)
            overlap = max(0.0, min(ag_end, side_ms) - max(ag_start, 0))
            row['ag_overlap_frac'] = min(1., overlap / row['ag_event_ms'])
            if mode == 'sm_busy':
                seen, per_sm, first, last = sm.coverage()
                covered = max(0., min(ag_end, last) - max(ag_start, first))
                row['sm_count'] = seen
                row['sm_min_ctas_per_sm'] = per_sm
                row['sm_full_ms'] = last - first
                row['sm_covered_ag_frac'] = min(1., covered / row['ag_event_ms'])
                row['ag_lead_before_sm_ms'] = max(0., first - ag_start)
                row['sm_busy_remaining_at_ag_start_ms'] = last - ag_start
                row['ag_tail_after_sm_ms'] = max(0., ag_end - last)
            else:
                row['d2h_overlap_frac'] = min(1., overlap / side_ms)
                row['d2h_remaining_at_ag_start_ms'] = side_ms - ag_start
        if mode != 'sm_busy':
            row['d2h_GBps'] = d2h_bytes / (side_ms * 1e6)
    return row


def batch_idle(args, calls, x, y, emit):
    # One sync per batch, not per AG. The same tensors/stream are reused.
    world = dist.get_world_size()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record(); end.record(); end.synchronize()
    rows = {name: [] for name in calls}
    names = list(calls)
    for trial in range(-args.warmup, args.repeats):
        shift = trial % len(names)
        for name in names[shift:] + names[:shift]:
            dist.barrier()
            start.record()
            begin = time.perf_counter_ns()
            for _ in range(args.batch_iters):
                calls[name]()
            end.record()
            end.synchronize()
            wall_ms = (time.perf_counter_ns() - begin) / (1e6 * args.batch_iters)
            gpu_ms = start.elapsed_time(end) / args.batch_iters
            if trial < 0:
                continue
            ranks = [None] * world
            dist.all_gather_object(ranks, (wall_ms, gpu_ms))
            rows[name].append(dict(ag_ms=max(r[0] for r in ranks), ag_event_ms=max(r[1] for r in ranks)))
    for name, samples in rows.items():
        median_ms = statistics.median(r['ag_ms'] for r in samples)
        emit(dict(batch_idle=name, batch_iters=args.batch_iters, graph=args.graph, ag_ms=median_ms,
                  alg_GBps=y.nbytes / (1e6 * median_ms), bus_GBps=(y.nbytes - x.nbytes) / (1e6 * median_ms),
                  samples=samples))


def benchmark(args, emit):
    from sm_load import SMLoad

    world = dist.get_world_size()
    comms = pair(args.unroll, args.ring, args.graph)
    gen = torch.Generator(device='cuda').manual_seed(9173 + dist.get_rank())
    x = torch.randint(256, (args.mib * MIB,), generator=gen, device='cuda', dtype=torch.uint8)
    y = torch.empty(world * x.numel(), device='cuda', dtype=x.dtype)
    emit(dict(input_bytes=x.nbytes, output_bytes=y.nbytes, slot_bytes=args.unroll * 16 * 1024,
              ring_depth=args.ring, slots_per_ag=comms[0].get_comm_slots(x),
              shared_bytes_off_on=[c.runtime.get_shared_memory_bytes() for c in comms]))
    dev = torch.randint(256, (args.d2h_mib * MIB,), generator=gen, device='cuda', dtype=torch.uint8)
    host = torch.empty_like(dev, device='cpu', pin_memory=True)
    sm = SMLoad()
    emit(dict(sm_count=sm.sms, sm_ctas_per_sm=sm.per_sm, sm_threads_per_cta=sm.block))
    side = torch.cuda.Stream()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    for ev in events:
        ev.record()  # CUDA events are lazily created
    torch.cuda.synchronize()  # init writes/releases complete before side-stream reads
    # Submit the entire D2H load with one launch. Host submission of a copy
    # can otherwise block on DMA, leaving no D2H work when AG is issued.
    # Only side traffic is captured here, not the AG under test. Use exactly
    # the same graph and pinned addresses for the D2H-only measurement.
    d2h_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(d2h_graph, stream=side):
        for _ in range(args.d2h_copies):
            host.copy_(dev, non_blocking=True)
    d2h_bytes = args.d2h_copies * dev.numel()  # uint8

    for mode in ('d2h_only', 'idle', 'sm_busy', 'd2h', 'd2h_after_ag'):
        modes = [None] if mode == 'd2h_only' else [False, True]
        samples = {on: [] for on in modes}
        for trial in range(-args.warmup, args.repeats):
            for on in (modes[::-1] if trial % 2 else modes):  # paired AB/BA
                with torch.cuda.nvtx.range(f'pace-bench/{mode}/{on}/{trial}'):
                    row = sample(comms[int(bool(on))], mode, x, y, d2h_graph, d2h_bytes,
                                 sm, args.sm_ms, side, events)
                if trial < 0:
                    continue
                ranks = [None] * world
                dist.all_gather_object(ranks, row)  # CPU-only, outside timers
                # Conservative: max latency/tail, min bandwidth/coverage/residency across ranks.
                worst_max = ('ag_ms', 'ag_event_ms', 'ag_lead_before_sm_ms', 'ag_tail_after_sm_ms')
                slow = {k: (max if k in worst_max else min)(r[k] for r in ranks) for k in row}
                if mode == 'sm_busy' and (slow['sm_count'] != sm.sms or slow['sm_min_ctas_per_sm'] != sm.per_sm
                                          or slow['sm_full_ms'] <= 0 or not slow['sm_inflight_at_host_start']):
                    raise RuntimeError(f'SM launch/overlap invalid: {slow}; expected {sm.per_sm} CTAs on '
                                       f'each of {sm.sms} SMs. Try larger --sm-ms or check other GPU users.')
                samples[on].append(slow)
        for on in modes:
            rows = samples[on]
            emit(dict(mode=mode, d2d_over_p2p=on, graph=args.graph,
                      median={k: statistics.median(r[k] for r in rows) for k in rows[0]}, samples=rows))
    sm.close()
    # Keep reference work out of the AG/SM/D2H measurements. Invalidate the
    # entire output independently for each route, so stale data cannot pass.
    nccl = None
    calls = {name: (lambda c=c: c.all_gather(x, out=y)) for name, c in zip(('off', 'on'), comms)}
    if args.verify_payload:
        nccl = dist.new_group(backend='nccl', device_id=x.device)
        ref = torch.empty_like(y)
        dist.all_gather_into_tensor(ref, x, group=nccl)
        for name in ('off', 'on'):
            torch.bitwise_not(ref, out=y)
            calls[name]()
            local_ok = all(torch.equal(got, want) for got, want in zip(y.split(x.numel()), ref.split(x.numel())))
            ranks = [None] * world
            dist.all_gather_object(ranks, local_ok)
            if not all(ranks):
                raise AssertionError(f'full-size {name} output differs from NCCL; rank checks: {ranks}')
            emit(dict(payload_check=name, bytes_per_rank=y.nbytes, all_ranks_equal=True, reference='NCCL'))
        del ref
        calls['nccl'] = lambda: dist.all_gather_into_tensor(y, x, group=nccl)
    if args.batch_iters:
        batch_idle(args, calls, x, y, emit)
    if nccl is not None:
        dist.destroy_process_group(nccl)
    destroy(comms)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--graph', action='store_true', help='time graph launches (correctness always tests both paths)')
    p.add_argument('--mib', type=int, default=64, help='AG input MiB per rank')
    p.add_argument('--unroll', type=int, default=256, help='slot size in units of 16 KiB (timed AG only)')
    p.add_argument('--ring', type=int, default=2, help='NVL and RDMA ring depth (timed AG only)')
    p.add_argument('--verify-payload', action='store_true',
                   help='after timing, compare both full-size AG outputs byte-for-byte against NCCL')
    p.add_argument('--d2h-mib', type=int, default=128, help='pinned D2H MiB/copy/rank')
    p.add_argument('--d2h-copies', type=int, default=2)
    p.add_argument('--batch-iters', type=int, default=0, help='also time this many consecutive idle AGs per sync; '
                   'include torch NCCL as a baseline when --verify-payload is set')
    p.add_argument('--sm-ms', type=int, default=20, help='bounded runtime per SM CTA in ms')
    p.add_argument('--warmup', type=int, default=3, help='untimed samples per configuration')
    p.add_argument('--repeats', type=int, default=8, help='measured samples per configuration')
    p.add_argument('--out', type=Path, help='also write JSONL to this file on rank 0 (overwrites)')
    args = p.parse_args()
    if min(args.mib, args.unroll, args.ring, args.d2h_mib, args.d2h_copies, args.sm_ms, args.warmup, args.repeats) < 1:
        p.error('sizes, durations and iteration counts must be positive')
    if args.batch_iters < 0:
        p.error('--batch-iters must be nonnegative')
    if os.environ['WORLD_SIZE'] != os.environ['LOCAL_WORLD_SIZE']:
        p.error('single-host torchrun required; use the adjacent native/ag.py runner for GIN/multi-node testing')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('gloo')
    args_json = dict(vars(args), out=str(args.out) if args.out else None)
    out = args.out.open('w') if args.out and dist.get_rank() == 0 else None
    def emit(obj):
        if dist.get_rank() == 0:
            line = json.dumps(obj)
            print(line, flush=True)
            if out:
                print(line, file=out, flush=True)
    try:
        emit(dict(world=dist.get_world_size(), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, args=args_json))
        # Explicit non-default caller stream: querying capture on legacy stream 0 is not portable.
        with torch.cuda.stream(torch.cuda.Stream()):
            check(False, emit)
            check(True, emit)
            if not args.check_only:
                benchmark(args, emit)
    finally:
        if out:
            out.close()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
