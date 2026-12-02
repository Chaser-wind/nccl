"""Four-rank, one-host 1 GiB/4 GiB PACE idle trace. No profiling in the timing run."""
import argparse
import json
import os
import statistics
import time

import torch
import torch.distributed as dist
from pace.ag import AGComm, CommConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--trace',action='store_true')
    p.add_argument('--out',required=True)
    a = p.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo')
    assert dist.get_world_size()==4
    torch.cuda.set_stream(torch.cuda.Stream())
    stream = torch.cuda.current_stream()
    pg = dist.new_group(backend='nccl',device_id=torch.device('cuda',rank))
    n = 1 << 30
    x = torch.randint(0,256,(n,),device='cuda',dtype=torch.uint8,generator=torch.Generator(device='cuda').manual_seed(1093+rank))
    y = torch.empty(n*4,device='cuda',dtype=torch.uint8)
    ref = torch.empty_like(y)
    dist.all_gather_into_tensor(ref,x,group=pg)
    stream.synchronize()
    print(f'instrumented rank {rank} pid {os.getpid()} device {x.device} torch {torch.__version__}',flush=True)
    specs = [('off16',1024,4,False,False),('on16',1024,4,True,False),('graph16',1024,4,False,True),('recommended',8192,2,False,False),('nccl',0,0,False,False)]
    with open(a.out if rank==0 else os.devnull,'w') as f:
        for name,unroll,depth,on,graph in specs:
            comm=None
            if name=='nccl':
                run=lambda: dist.all_gather_into_tensor(y,x,group=pg)
            else:
                if name=='recommended':
                    comm=AGComm(dist.group.WORLD,4)  # exercise real API defaults, not a hand-built facsimile
                else:
                    cfg=CommConfig(slot_unroll=unroll,nvl_ring_size=depth,rdma_ring_size=depth,num_sms=0)
                    cfg.ag_zero_sm.use_graph=graph
                    cfg.ag_zero_sm.d2d_over_p2p=on
                    comm=AGComm(dist.group.WORLD,4,config=cfg)
                assert comm.get_comm_slots(x)==n//(unroll*16384)
                run=lambda: comm.all_gather(x,out=y)
            torch.bitwise_not(ref,out=y)
            for _ in range(6):
                run()
            stream.synchronize()
            assert all(torch.equal(lhs,rhs) for lhs,rhs in zip(y.split(n),ref.split(n)))
            stream.synchronize()
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2));start.record();end.record();end.synchronize()
            batches=1 if a.trace else 15
            calls=5 if a.trace else 8
            samples=[]
            for trial in range(batches):
                dist.barrier()
                with torch.cuda.nvtx.range(f'detail/{name}/r{rank}/batch{trial}'):
                    start.record(); tb=time.perf_counter_ns()
                    for i in range(calls):
                        if a.trace:
                            with torch.cuda.nvtx.range(f'issue/{name}/r{rank}/i{i}'):
                                run()
                        else:
                            run()
                    end.record();end.synchronize();te=time.perf_counter_ns()
                results=[None]*4
                dist.all_gather_object(results,[(te-tb)/(1e6*calls),start.elapsed_time(end)/calls])
                samples.append(results)
            wall=statistics.median(max(r[0] for r in batch) for batch in samples)
            gpu=statistics.median(max(r[1] for r in batch) for batch in samples)
            row=dict(case=name,trace=a.trace,slot_mib=unroll/64,depth=depth,calls=calls,rank_wall_gpu_ms=samples,wall_ms=wall,event_ms=gpu,bus_GBps=3*n/(1e6*wall),verified_full_output=True)
            print(json.dumps(row),file=f,flush=True)
            if rank==0: print('DONE',name,wall,gpu,row['bus_GBps'],flush=True)
            dist.barrier()
            if comm is not None: comm.destroy()
            dist.barrier()
    dist.destroy_process_group(pg);dist.destroy_process_group()

if __name__=='__main__': main()
