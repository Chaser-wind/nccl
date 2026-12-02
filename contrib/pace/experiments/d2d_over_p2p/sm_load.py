"""Bounded FP32 co-runner for the thread-slot limit on every SM (Linux CUDA)."""
import ctypes as C
import math
from collections import Counter

import torch


# Also bracket the CUDA timing events with tiny, untimed GPU clock markers. This
# maps the per-CTA %globaltimer timestamps to the AG event timeline without
# assuming a relationship between the host and GPU clocks.
_PTX = b"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry stamp(.param .u64 dst) {
    .reg .b64 addr, t;
    ld.param.u64 addr, [dst];
    mov.u64 t, %globaltimer;
    st.global.u64 [addr], t;
    ret;
}
.visible .entry busy(.param .u64 records, .param .u64 duration) {
    .reg .b64 base, addr, offset, start, now, deadline, tmp;
    .reg .b32 tid, bid, sm, bits;
    .reg .f32 x;
    .reg .pred p;
    ld.param.u64 base, [records];
    ld.param.u64 deadline, [duration];
    mov.u32 bid, %ctaid.x;
    mov.u32 tid, %tid.x;
    mov.u32 sm, %smid;
    mul.wide.u32 offset, bid, 24;
    add.u64 addr, base, offset;
    cvt.rn.f32.u32 x, tid;
    mov.u64 start, %globaltimer;
    add.u64 deadline, deadline, start;
loop:
""" + b"    fma.rn.f32 x, x, 0f3f7ffffe, 0f3e000000;\n" * 32 + b"""
    mov.u64 now, %globaltimer;
    setp.lt.u64 p, now, deadline;
    @p bra loop;
    // Keep every lane's work observable; no global memory traffic *inside* the loop.
    mov.b32 bits, x;
    mov.u32 sm, %ntid.x;
    mad.lo.u32 bid, bid, sm, tid;
    mul.wide.u32 offset, bid, 4;
    mov.u32 bid, %nctaid.x;
    mul.wide.u32 tmp, bid, 24;
    add.u64 offset, offset, tmp;
    add.u64 offset, offset, base;
    st.global.u32 [offset], bits;
    setp.ne.u32 p, tid, 0;
    @p bra done;
    mov.u32 sm, %smid;
    cvt.u64.u32 tmp, sm;
    st.global.u64 [addr], tmp;
    st.global.u64 [addr+8], start;
    st.global.u64 [addr+16], now;
done:
    ret;
}
"""


class SMLoad:
    def __init__(self):
        self.sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        self.driver = C.CDLL('libcuda.so.1')
        max_threads = C.c_int()
        self._check(self.driver.cuDeviceGetAttribute(C.byref(max_threads), 39, torch.cuda.current_device()))
        self.block = math.gcd(1024, max_threads.value)  # e.g. 1536 -> 3 x 512, 2048 -> 2 x 1024
        self.per_sm = max_threads.value // self.block
        self.grid = self.sms * self.per_sm
        self.stamps = torch.empty(2, device='cuda', dtype=torch.int64)
        self.storage = torch.empty(self.grid * (3 + self.block // 2), device='cuda', dtype=torch.int64)
        self.records = self.storage[:self.grid * 3].view(self.grid, 3)
        self.module = C.c_void_p()
        self._check(self.driver.cuModuleLoadData(C.byref(self.module), _PTX))
        self.busy, self.stamp = C.c_void_p(), C.c_void_p()
        for fn, name in [(self.busy, b'busy'), (self.stamp, b'stamp')]:
            self._check(self.driver.cuModuleGetFunction(C.byref(fn), self.module, name))

    @staticmethod
    def _check(code):
        if code != 0:
            raise RuntimeError(f'SM co-runner: CUDA driver error {code}')

    def _launch(self, fn, stream, grid, block, *values):
        args = [C.c_uint64(v) for v in values]
        params = (C.c_void_p * len(args))(*(C.addressof(v) for v in args))
        self._check(self.driver.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0,
                                              C.c_void_p(stream.cuda_stream), params, None))

    def launch(self, stream, ms, origin):
        self._launch(self.stamp, stream, 1, 1, self.stamps.data_ptr())
        origin.record(stream)
        self._launch(self.stamp, stream, 1, 1, self.stamps.data_ptr() + 8)
        self._launch(self.busy, stream, self.grid, self.block, self.records.data_ptr(), int(ms * 1e6))

    def coverage(self):
        # After both streams drain: a conservative interval (ms after 'origin')
        # within which *all* CTAs were running. The stamps bound origin's GPU time.
        lo, hi = self.stamps.tolist()
        rows = self.records.tolist()
        counts = Counter(r[0] for r in rows)
        first = (max(r[1] for r in rows) - lo) / 1e6
        last = (min(r[2] for r in rows) - hi) / 1e6
        return len(counts), min(counts.values()), first, last

    def close(self):
        self._check(self.driver.cuModuleUnload(self.module))
