"""Zero-Dependency Python Wrapper for `veric-systems` v1.5 VeriRoute-SQ8 Dynamic Graph ANN.

Provides 3-line Python access to `vs_merit_graph.h` + `vs_crouting.h`:
  - 4x-compressed outlier-resistant Block-128 FWHT + AVX2 SQ8 routing (`dim_rot == dim` on 768D/1536D)
  - Zero-rebuild ABA-safe in-place deletion (`delete(slot)` -> 0 stale IDs, 0 slot growth on reuse)
  - Lock-free OpenMP multi-core batch search (`search_batch()`) verified 0 data races under TSan

Example:
    from python.veric_ann import VeriRouteIndex
    idx = VeriRouteIndex(dim=768, max_deg=32, use_fwht=True)
    slots = idx.add_batch(vectors, ids=range(len(vectors)))
    idx.delete(slots[0])
    ids, dists = idx.search(query_vec, k=10, ef=64)
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from typing import Iterable, Sequence

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_INCLUDE = os.path.join(_ROOT, "include")
_SHIM_C = os.path.join(_HERE, "_veric_ann_shim.c")
_SHIM_SO = os.path.join(_HERE, "_veric_ann_shim.so")
_LIB: ctypes.CDLL | None = None


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    need_build = not os.path.isfile(_SHIM_SO)
    if not need_build:
        so_mtime = os.path.getmtime(_SHIM_SO)
        deps = [_SHIM_C, os.path.join(_INCLUDE, "vs_merit_graph.h"), os.path.join(_INCLUDE, "vs_crouting.h")]
        need_build = any(os.path.getmtime(p) > so_mtime for p in deps if os.path.isfile(p))
    if need_build:
        cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("No C compiler (gcc/clang) found to compile _veric_ann_shim.c")
        cmd = [
            cc, "-std=c99", "-O3", "-march=native", "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Werror", "-fopenmp",
            f"-I{_INCLUDE}", _SHIM_C, "-o", _SHIM_SO, "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            # Portable fallback without -fopenmp / -march=native if unsupported
            cmd_fb = [
                cc, "-std=c99", "-O3", "-shared", "-fPIC",
                "-Wall", "-Wextra", "-Werror",
                f"-I{_INCLUDE}", _SHIM_C, "-o", _SHIM_SO, "-lm",
            ]
            res2 = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
            if res2.returncode != 0:
                raise RuntimeError(f"Failed to build _veric_ann_shim.so:\n{res.stderr}\n{res2.stderr}")

    lib = ctypes.CDLL(_SHIM_SO)
    lib.veric_ann_create.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_float, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64,
    ]
    lib.veric_ann_create.restype = ctypes.c_void_p
    lib.veric_ann_free.argtypes = [ctypes.c_void_p]
    lib.veric_ann_free.restype = None
    lib.veric_ann_add.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32)]
    lib.veric_ann_add.restype = ctypes.c_int
    lib.veric_ann_add_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.veric_ann_add_batch.restype = ctypes.c_int
    lib.veric_ann_delete_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.veric_ann_delete_slot.restype = ctypes.c_int
    lib.veric_ann_sync.argtypes = [ctypes.c_void_p]
    lib.veric_ann_sync.restype = ctypes.c_int
    lib.veric_ann_search.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.veric_ann_search.restype = ctypes.c_int
    lib.veric_ann_search_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.veric_ann_search_batch.restype = ctypes.c_int
    lib.veric_ann_live_count.argtypes = [ctypes.c_void_p]
    lib.veric_ann_live_count.restype = ctypes.c_uint32
    lib.veric_ann_allocated_slots.argtypes = [ctypes.c_void_p]
    lib.veric_ann_allocated_slots.restype = ctypes.c_uint32
    lib.veric_ann_rot_dim.argtypes = [ctypes.c_void_p]
    lib.veric_ann_rot_dim.restype = ctypes.c_uint32
    _LIB = lib
    return lib


def _to_f32_flat(vec_or_mat, expected_cols: int):
    """Zero-copy fast path for contiguous float32 numpy arrays; pure-Python fallback for lists."""
    if hasattr(vec_or_mat, "ctypes") and hasattr(vec_or_mat, "dtype"):
        import numpy as np
        arr = np.ascontiguousarray(vec_or_mat, dtype=np.float32)
        if arr.ndim == 1:
            assert arr.shape[0] == expected_cols, f"Expected dim={expected_cols}, got {arr.shape[0]}"
            return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, arr
        assert arr.ndim == 2 and arr.shape[1] == expected_cols, f"Expected shape (N, {expected_cols}), got {arr.shape}"
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(arr.shape[0]), arr

    seq = list(vec_or_mat)
    if not seq:
        return (ctypes.c_float * 0)(), 0, None
    if isinstance(seq[0], (int, float)):
        assert len(seq) == expected_cols, f"Expected dim={expected_cols}, got {len(seq)}"
        buf = (ctypes.c_float * expected_cols)(*seq)
        return buf, 1, buf
    n = len(seq)
    flat = []
    for row in seq:
        assert len(row) == expected_cols, f"Row dim mismatch: expected {expected_cols}, got {len(row)}"
        flat.extend(row)
    buf = (ctypes.c_float * (n * expected_cols))(*flat)
    return buf, n, buf


class VeriRouteIndex:
    """Dynamic zero-rebuild 4x-compressed FWHT-SQ8 vector index backed by `veric-systems` C99."""

    def __init__(
        self,
        dim: int,
        *,
        initial_capacity: int = 1024,
        max_deg: int = 32,
        ef_construction: int = 64,
        alpha: float = 1.2,
        use_fwht: bool = True,
        rerank_k: int = 0,
        rot_seed: int = 0x56455249433135,
    ) -> None:
        self._lib = _load_lib()
        self.dim = int(dim)
        self._handle = self._lib.veric_ann_create(
            self.dim, int(initial_capacity), int(max_deg), int(ef_construction),
            float(alpha), 1 if use_fwht else 0, int(rerank_k), int(rot_seed),
        )
        if not self._handle:
            raise MemoryError("veric_ann_create failed")

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            self._lib.veric_ann_free(h)
            self._handle = None

    @property
    def live_count(self) -> int:
        return int(self._lib.veric_ann_live_count(self._handle))

    @property
    def allocated_slots(self) -> int:
        return int(self._lib.veric_ann_allocated_slots(self._handle))

    @property
    def rot_dim(self) -> int:
        return int(self._lib.veric_ann_rot_dim(self._handle))

    def add(self, vector: Sequence[float], ext_id: int) -> int:
        ptr, n, _keep = _to_f32_flat(vector, self.dim)
        assert n == 1
        slot = ctypes.c_uint32(0)
        rc = self._lib.veric_ann_add(self._handle, int(ext_id), ptr, ctypes.byref(slot))
        if rc != 0:
            raise RuntimeError(f"veric_ann_add failed with code {rc}")
        return int(slot.value)

    def add_batch(self, vectors, ids: Iterable[int] | None = None) -> list[int]:
        ptr, n, _keep = _to_f32_flat(vectors, self.dim)
        if n == 0:
            return []
        id_arr = (ctypes.c_uint64 * n)(*(int(x) for x in (range(n) if ids is None else ids)))
        slots_arr = (ctypes.c_uint32 * n)()
        rc = self._lib.veric_ann_add_batch(self._handle, n, id_arr, ptr, slots_arr)
        if rc != 0:
            raise RuntimeError(f"veric_ann_add_batch failed with code {rc}")
        return [int(slots_arr[i]) for i in range(n)]

    def delete(self, slot: int) -> None:
        rc = self._lib.veric_ann_delete_slot(self._handle, int(slot))
        if rc != 0:
            raise RuntimeError(f"veric_ann_delete_slot({slot}) failed with code {rc}")

    def sync(self) -> None:
        rc = self._lib.veric_ann_sync(self._handle)
        if rc != 0:
            raise RuntimeError(f"veric_ann_sync failed with code {rc}")

    def search(self, query, k: int = 10, ef: int = 64) -> tuple[list[int], list[float]]:
        ptr, n, _keep = _to_f32_flat(query, self.dim)
        assert n == 1
        ids_out = (ctypes.c_uint64 * k)()
        dists_out = (ctypes.c_float * k)()
        cnt = ctypes.c_uint32(0)
        rc = self._lib.veric_ann_search(self._handle, ptr, int(k), int(ef), ids_out, dists_out, ctypes.byref(cnt))
        if rc != 0:
            raise RuntimeError(f"veric_ann_search failed with code {rc}")
        c = int(cnt.value)
        return [int(ids_out[i]) for i in range(c)], [float(dists_out[i]) for i in range(c)]

    def search_batch(self, queries, k: int = 10, ef: int = 64) -> tuple[list[list[int]], list[list[float]]]:
        """Lock-free OpenMP multi-core batch search (TSan-verified 0 data races)."""
        ptr, nq, _keep = _to_f32_flat(queries, self.dim)
        if nq == 0:
            return [], []
        ids_out = (ctypes.c_uint64 * (nq * k))()
        dists_out = (ctypes.c_float * (nq * k))()
        cnts = (ctypes.c_uint32 * nq)()
        rc = self._lib.veric_ann_search_batch(self._handle, nq, ptr, int(k), int(ef), ids_out, dists_out, cnts)
        if rc != 0:
            raise RuntimeError(f"veric_ann_search_batch failed with code {rc}")
        all_ids, all_dists = [], []
        for qi in range(nq):
            c = int(cnts[qi])
            base = qi * k
            all_ids.append([int(ids_out[base + j]) for j in range(c)])
            all_dists.append([float(dists_out[base + j]) for j in range(c)])
        return all_ids, all_dists


if __name__ == "__main__":
    import random
    rng = random.Random(20261209)
    D, N = 768, 256
    idx = VeriRouteIndex(dim=D, initial_capacity=N, max_deg=16, ef_construction=32, use_fwht=True)
    assert idx.rot_dim == 768, f"Expected zero-padding dim_rot=768, got {idx.rot_dim}"
    vecs = [[rng.gauss(0.0, 1.0) + (15.0 if j < 3 else 0.0) for j in range(D)] for _ in range(N)]
    slots = idx.add_batch(vecs, ids=range(1000, 1000 + N))
    idx.sync()
    # Delete half in place (zero rebuild, zero stale IDs)
    deleted_ids = set()
    for i in range(0, N, 2):
        idx.delete(slots[i])
        deleted_ids.add(1000 + i)
    assert idx.live_count == N // 2
    # Reuse 32 slots with O(D) incremental SQ8 sync (zero slot growth!)
    for i in range(32):
        idx.add([rng.gauss(0.0, 1.0) for _ in range(D)], ext_id=9000 + i)
    assert idx.allocated_slots == N, f"Expected 0 slot growth ({N}), got {idx.allocated_slots}"
    ids_b, dists_b = idx.search_batch(vecs[:16], k=5, ef=32)
    for row in ids_b:
        assert not (set(row) & deleted_ids), f"Stale deleted ID returned: {set(row) & deleted_ids}"
    print(f"VeriRouteIndex Python self-test PASSED | dim_rot={idx.rot_dim} | live={idx.live_count} | slots={idx.allocated_slots} | stale=0")
