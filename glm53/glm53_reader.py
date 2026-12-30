#!/usr/bin/env python3
"""glm53_reader.py -- read GLM-5.3 checkpoint pieces (one decoder layer at a time) onto a GPU fast.

A three-stage pipeline:
  1. reader thread: parallel preads of the raw safetensors bytes (O_DIRECT by default, so the 755 GB
     checkpoint does not churn the page cache) into page-locked host buffers (double-buffered);
  2. uploader thread: one H2D copy per piece from the pinned buffer into a raw uint8 GPU buffer
     (also double-buffered), on its own CUDA stream;
  3. the caller: takes a ready GPU buffer, makes typed views of the tensors in it (`Piece.get`),
     dequantises / assembles them (glm53_stream.assemble_layer), then hands the buffer back with
     `release(piece, event)`; the uploader waits on that CUDA event before overwriting the buffer.
So while the caller computes layer i, layer i+1 is being uploaded and layer i+2 read from disk.

Byte layout: tensors are read in contiguous spans exactly as they sit in the shard files (adjacent
tensors of one piece are merged into one span), each span placed at a 4096-aligned buffer offset
matching the 4096-aligned file offset it was read from. Tensor alignment inside the buffer therefore
equals its alignment in the file (all element-aligned in this checkpoint; checked at plan time).

Views returned by `Piece.get` alias a buffer that will be reused: callers must copy (dequantising
does; glm53_stream.assemble_layer clones the rest).
"""
from __future__ import annotations

import json
import os
import queue
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch

ALIGN = 4096
DTYPES = {
    "F8_E4M3": (torch.float8_e4m3fn, 1),
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "I64": (torch.int64, 8),
    "I32": (torch.int32, 4),
    "U8": (torch.uint8, 1),
}


def _down(x: int) -> int:
    return x - x % ALIGN


def _up(x: int) -> int:
    return -(-x // ALIGN) * ALIGN


@dataclass(frozen=True)
class TensorInfo:
    name: str
    path: str
    start: int  # absolute byte offset in the shard file
    end: int
    dtype: str
    shape: tuple


class SafetensorsIndex:
    """Every tensor's (file, absolute byte range, dtype, shape), from the shard headers."""

    def __init__(self, ckpt: str):
        self.ckpt = ckpt
        wmap = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
        self.tensors: dict[str, TensorInfo] = {}
        self.filesize: dict[str, int] = {}
        for shard in sorted(set(wmap.values())):
            path = os.path.join(ckpt, shard)
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            base = 8 + n
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                s, e = v["data_offsets"]
                self.tensors[k] = TensorInfo(k, path, base + s, base + e, v["dtype"], tuple(v["shape"]))
            self.filesize[path] = os.path.getsize(path)
        missing, extra = set(wmap) - set(self.tensors), set(self.tensors) - set(wmap)
        if missing or extra:
            raise RuntimeError(f"index/header mismatch: missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}")
        for k, shard in wmap.items():
            if os.path.basename(self.tensors[k].path) != shard:
                raise RuntimeError(f"{k}: index says {shard}, header found it in {self.tensors[k].path}")

    def names(self, prefixes) -> list[str]:
        if isinstance(prefixes, str):
            prefixes = (prefixes,)
        return sorted(n for n in self.tensors if n.startswith(tuple(prefixes)))

    def plan(self, prefixes, merge_gap: int = 0) -> "Plan":
        """Spans covering every tensor under `prefixes`. Tensors closer than `merge_gap` bytes in one
        file share a span (the gap bytes are read and wasted; 0 = merge only touching tensors)."""
        names = self.names(prefixes)
        if not names:
            raise KeyError(f"no tensors under {prefixes}")
        by_file: dict[str, list[TensorInfo]] = {}
        for n in names:
            t = self.tensors[n]
            by_file.setdefault(t.path, []).append(t)
        spans, where, buf = [], {}, 0
        payload = 0
        for path in sorted(by_file):
            ts = sorted(by_file[path], key=lambda t: t.start)
            groups, cur = [], [ts[0]]
            for t in ts[1:]:
                if t.start - cur[-1].end <= merge_gap:
                    cur.append(t)
                else:
                    groups.append(cur)
                    cur = [t]
            groups.append(cur)
            for g in groups:
                fo = _down(g[0].start)
                ln = _up(g[-1].end) - fo
                spans.append((path, fo, ln, buf))
                for t in g:
                    off = buf + (t.start - fo)
                    dt, es = DTYPES[t.dtype]
                    if off % es:
                        raise RuntimeError(f"{t.name}: buffer offset {off} not aligned to {es}")
                    where[t.name] = (off, t.end - t.start, t.dtype, t.shape)
                    payload += t.end - t.start
                buf += ln
        return Plan(tuple(prefixes) if not isinstance(prefixes, str) else (prefixes,), names, spans, where,
                    buf, payload)


@dataclass
class Plan:
    prefixes: tuple
    names: list
    spans: list  # (path, file_offset, length, buffer_offset), all 4096-aligned
    where: dict  # name -> (buffer_offset, nbytes, dtype, shape)
    buf_bytes: int
    payload_bytes: int


@dataclass
class Piece:
    """One plan's bytes resident in a GPU raw buffer."""
    key: object
    plan: Plan
    raw: torch.Tensor  # uint8 view of the GPU buffer holding it
    slot: int
    info: dict = field(default_factory=dict)

    def get(self, name: str) -> torch.Tensor:
        off, nb, dt, shape = self.plan.where[name]
        tdt, es = DTYPES[dt]
        return self.raw[off:off + nb].view(tdt).view(shape)


def _alloc_pinned(nbytes: int) -> tuple[torch.Tensor, np.ndarray]:
    """Exactly `nbytes` of page-locked host memory, 4096-aligned (cudaHostRegister on a numpy buffer;
    torch's pin_memory allocator rounds a 10 GB request up to the next power of two)."""
    raw = np.empty(nbytes + ALIGN, dtype=np.uint8)
    off = (-raw.ctypes.data) % ALIGN
    arr = raw[off:off + nbytes]
    rc = torch.cuda.cudart().cudaHostRegister(arr.ctypes.data, nbytes, 0)
    if int(rc) != 0:
        raise RuntimeError(f"cudaHostRegister failed: {rc}")
    t = torch.from_numpy(arr)
    if not t.is_pinned():
        raise RuntimeError("registered buffer does not report as pinned")
    return t, arr


def _pread_into(fd: int, foff: int, mv: memoryview, n: int, fsize: int) -> int:
    done = 0
    want = max(0, min(n, fsize - foff))  # bytes that exist in the file
    while done < want:
        got = os.preadv(fd, [mv[done:n]], foff + done)
        if got <= 0:
            break
        done += got
    if done < want:
        raise IOError(f"short read: fd {fd} off {foff}: {done} of {want}")
    return done


class Streamer:
    """Background read + upload of a fixed sequence of plans. Iterate with `next()`; give each piece
    back with `release(piece, event)` once the GPU work that reads it has been enqueued."""

    def __init__(self, index: SafetensorsIndex, jobs: list, device, *, n_pinned: int = 2, n_gpu: int = 2,
                 threads: int = 16, chunk: int = 32 << 20, direct: bool = True):
        self.index, self.jobs, self.device = index, jobs, torch.device(device)
        self.direct, self.chunk = direct, chunk
        cap = max(p.buf_bytes for _, p in jobs)
        self.cap = cap
        t0 = time.perf_counter()
        self.pinned = [_alloc_pinned(cap) for _ in range(n_pinned)]
        self.pin_s = time.perf_counter() - t0
        self.gpu = [torch.empty(cap, dtype=torch.uint8, device=self.device) for _ in range(n_gpu)]
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.pool = ThreadPoolExecutor(max_workers=threads)
        flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
        self.fds = {p: os.open(p, flags) for p in index.filesize}
        self.free_pinned: queue.Queue = queue.Queue()
        for i in range(n_pinned):
            self.free_pinned.put(i)
        self.free_gpu: queue.Queue = queue.Queue()
        for i in range(n_gpu):
            self.free_gpu.put((i, None))
        self.read_q: queue.Queue = queue.Queue()
        self.ready_q: queue.Queue = queue.Queue()
        self._stop = False
        self.t_reader = threading.Thread(target=self._reader, name="glm53-reader", daemon=True)
        self.t_upload = threading.Thread(target=self._uploader, name="glm53-upload", daemon=True)
        self.t_reader.start()
        self.t_upload.start()

    # ---- stage 1: disk -> pinned
    def _read_plan(self, plan: Plan, arr: np.ndarray):
        mv = memoryview(arr)
        futs = []
        for path, fo, ln, bo in plan.spans:
            fd, fs = self.fds[path], self.index.filesize[path]
            o = 0
            while o < ln:
                n = min(self.chunk, ln - o)
                futs.append(self.pool.submit(_pread_into, fd, fo + o, mv[bo + o:bo + o + n], n, fs))
                o += n
        return sum(f.result() for f in futs)

    def _reader(self):
        try:
            for key, plan in self.jobs:
                t0 = time.perf_counter()
                pid = self.free_pinned.get()
                if self._stop:
                    return
                t1 = time.perf_counter()
                got = self._read_plan(plan, self.pinned[pid][1])
                t2 = time.perf_counter()
                self.read_q.put((key, plan, pid, {"read_wait_buf_s": t1 - t0, "read_s": t2 - t1,
                                                  "read_bytes": got, "read_t_end": t2}))
        except BaseException as e:  # surfaced to the caller by next()
            self.read_q.put(("__error__", e, None, None))

    # ---- stage 2: pinned -> GPU raw buffer
    def _uploader(self):
        try:
            for _ in range(len(self.jobs)):
                key, plan, pid, info = self.read_q.get()
                if key == "__error__":
                    self.ready_q.put((key, plan, None, None))
                    return
                t0 = time.perf_counter()
                slot, ev = self.free_gpu.get()
                if self._stop:
                    return
                t1 = time.perf_counter()
                with torch.cuda.stream(self.copy_stream):
                    if ev is not None:
                        self.copy_stream.wait_event(ev)
                    n = plan.buf_bytes
                    self.gpu[slot][:n].copy_(self.pinned[pid][0][:n], non_blocking=True)
                self.copy_stream.synchronize()
                t2 = time.perf_counter()
                self.free_pinned.put(pid)
                info.update({"upload_wait_slot_s": t1 - t0, "h2d_s": t2 - t1, "upload_t_end": t2})
                self.ready_q.put((key, plan, slot, info))
        except BaseException as e:
            self.ready_q.put(("__error__", e, None, None))

    # ---- stage 3: the caller
    def next(self) -> Piece:
        t0 = time.perf_counter()
        key, plan, slot, info = self.ready_q.get()
        if key == "__error__":
            raise RuntimeError(f"streamer failed: {plan!r}") from plan
        info["caller_wait_s"] = time.perf_counter() - t0
        return Piece(key, plan, self.gpu[slot][:plan.buf_bytes], slot, info)

    def release(self, piece: Piece, event: torch.cuda.Event | None = None):
        """Give the GPU buffer back. `event` (recorded on the stream that read it) is waited on by the
        copy stream before the buffer is overwritten; None means: synchronise the device now."""
        if event is None:
            torch.cuda.synchronize(self.device)
        self.free_gpu.put((piece.slot, event))

    def close(self):
        self._stop = True
        self.free_pinned.put(0)
        self.free_gpu.put((0, None))
        self.pool.shutdown(wait=True, cancel_futures=True)
        for fd in self.fds.values():
            os.close(fd)
        for t, arr in self.pinned:
            torch.cuda.cudart().cudaHostUnregister(arr.ctypes.data)
        self.pinned = []
        self.gpu = []
