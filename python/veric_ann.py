"""Zero-Dependency Python Wrapper for `veric-systems` v1.5.2 VeriRoute-SQ8 Dynamic Graph ANN.

Provides 3-line Python access to `vs_merit_graph.h` + `vs_crouting.h`:
  - 4x traversal working-set SQ8 code compression + Block-128 FWHT (`dim_rot == dim` on 768D/1536D);
    note: FP32 vectors remain resident for exact top-R reranking unless `rerank_k=-1` (pure SQ8 mode)
  - Zero-rebuild ABA-safe in-place deletion (`delete(slot)` -> 0 stale IDs, 0 slot growth on reuse)
  - Lock-free OpenMP multi-core READ-ONLY batch search (`search_batch()`) on a quiescent index
    (verified 0 data races under 8-thread TSan; mutations must be externally serialized from reads)
  - Strict runtime input validation (`ValueError`, safe even under `python3 -O`)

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
    lib.veric_ann_search_fp32.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.veric_ann_search_fp32.restype = ctypes.c_int
    lib.veric_ann_memory_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.veric_ann_memory_stats.restype = None
    lib.veric_ann_saturation_ratio.argtypes = [ctypes.c_void_p]
    lib.veric_ann_saturation_ratio.restype = ctypes.c_double
    lib.veric_ann_nonfinite_skipped.argtypes = [ctypes.c_void_p]
    lib.veric_ann_nonfinite_skipped.restype = ctypes.c_uint64
    _LIB = lib
    return lib


VS_SQ8_MAX_DIM_PAD = 32768
VS_SQ8_NO_RERANK = 0xFFFFFFFF


def _to_f32_flat(vec_or_mat, expected_cols: int):
    """Zero-copy fast path for contiguous float32 numpy arrays; pure-Python fallback for lists.

    Always raises explicit ValueError (never assert) so validation holds under `python3 -O`.
    """
    if expected_cols <= 0:
        raise ValueError(f"expected_cols must be positive, got {expected_cols}")
    if hasattr(vec_or_mat, "ctypes") and hasattr(vec_or_mat, "dtype"):
        import numpy as np
        arr = np.ascontiguousarray(vec_or_mat, dtype=np.float32)
        if arr.ndim == 1:
            if arr.shape[0] != expected_cols:
                raise ValueError(f"Expected 1D vector of length {expected_cols}, got shape {arr.shape}")
            return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, arr
        if arr.ndim != 2 or arr.shape[1] != expected_cols:
            raise ValueError(f"Expected 2D array of shape (N, {expected_cols}), got shape {arr.shape}")
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(arr.shape[0]), arr

    seq = list(vec_or_mat)
    if not seq:
        return (ctypes.c_float * 0)(), 0, None
    if isinstance(seq[0], (int, float)) and not isinstance(seq[0], bool):
        if len(seq) != expected_cols:
            raise ValueError(f"Expected 1D vector of length {expected_cols}, got {len(seq)}")
        buf = (ctypes.c_float * expected_cols)(*seq)
        return buf, 1, buf
    n = len(seq)
    flat = []
    for idx_r, row in enumerate(seq):
        if isinstance(row, (int, float, bool)) or not hasattr(row, "__len__"):
            raise ValueError(f"Row {idx_r} is not a sequence of floats")
        if len(row) != expected_cols:
            raise ValueError(f"Row {idx_r} dim mismatch: expected {expected_cols}, got {len(row)}")
        flat.extend(float(x) for x in row)
    buf = (ctypes.c_float * (n * expected_cols))(*flat)
    return buf, n, buf


class VeriRouteIndex:
    """Dynamic zero-rebuild FWHT-SQ8 vector index backed by `veric-systems` C99.

    Concurrency contract: `search_batch` is lock-free for concurrent READERS on a
    quiescent index; mutating calls (`add`, `add_batch`, `delete`, `sync`) must NOT
    overlap with concurrent searches.
    """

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
        dim_i = int(dim)
        if dim_i <= 0 or dim_i > VS_SQ8_MAX_DIM_PAD:
            raise ValueError(f"dim must be in [1, {VS_SQ8_MAX_DIM_PAD}], got {dim_i}")
        if int(initial_capacity) <= 0:
            raise ValueError(f"initial_capacity must be >= 1, got {initial_capacity}")
        if int(max_deg) <= 0 or int(ef_construction) <= 0:
            raise ValueError(f"max_deg and ef_construction must be >= 1, got {max_deg}, {ef_construction}")
        if float(alpha) < 1.0:
            raise ValueError(f"alpha must be >= 1.0, got {alpha}")
        rk_i = VS_SQ8_NO_RERANK if int(rerank_k) < 0 else int(rerank_k)
        if rk_i != VS_SQ8_NO_RERANK and rk_i > 0x7FFFFFFF:
            raise ValueError(f"rerank_k out of range: {rerank_k}")

        self._lib = _load_lib()
        self.dim = dim_i
        self._handle = self._lib.veric_ann_create(
            self.dim, int(initial_capacity), int(max_deg), int(ef_construction),
            float(alpha), 1 if use_fwht else 0, rk_i, int(rot_seed) & 0xFFFFFFFFFFFFFFFF,
        )
        if not self._handle:
            raise ValueError(
                f"veric_ann_create failed (dim={dim_i}, use_fwht={use_fwht}; "
                f"note rotated padded dim must not exceed {VS_SQ8_MAX_DIM_PAD})"
            )

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            self._lib.veric_ann_free(h)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "VeriRouteIndex":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _check_open(self) -> int:
        h = getattr(self, "_handle", None)
        if not h:
            raise ValueError("VeriRouteIndex handle is closed")
        return h

    @property
    def live_count(self) -> int:
        return int(self._lib.veric_ann_live_count(self._check_open()))

    @property
    def allocated_slots(self) -> int:
        return int(self._lib.veric_ann_allocated_slots(self._check_open()))

    @property
    def rot_dim(self) -> int:
        return int(self._lib.veric_ann_rot_dim(self._check_open()))

    @property
    def saturation_ratio(self) -> float:
        return float(self._lib.veric_ann_saturation_ratio(self._check_open()))

    @property
    def nonfinite_skipped(self) -> int:
        return int(self._lib.veric_ann_nonfinite_skipped(self._check_open()))

    def memory_bytes(self) -> dict[str, int]:
        """Return exact resident memory breakdown in bytes (FP32, SQ8 codes, graph metadata, total)."""
        h = self._check_open()
        fp32_b = ctypes.c_uint64(0)
        sq8_b = ctypes.c_uint64(0)
        graph_b = ctypes.c_uint64(0)
        tot_b = ctypes.c_uint64(0)
        self._lib.veric_ann_memory_stats(
            h, ctypes.byref(fp32_b), ctypes.byref(sq8_b), ctypes.byref(graph_b), ctypes.byref(tot_b)
        )
        return {
            "fp32_vectors_bytes": int(fp32_b.value),
            "sq8_codes_bytes": int(sq8_b.value),
            "graph_adj_meta_bytes": int(graph_b.value),
            "total_resident_bytes": int(tot_b.value),
        }

    def add(self, vector: Sequence[float], ext_id: int) -> int:
        h = self._check_open()
        eid = int(ext_id)
        if eid < 0 or eid > 0xFFFFFFFFFFFFFFFF:
            raise ValueError(f"ext_id must be uint64, got {eid}")
        ptr, n, _keep = _to_f32_flat(vector, self.dim)
        if n != 1:
            raise ValueError(f"add() expects a single vector (n=1), got n={n}")
        slot = ctypes.c_uint32(0)
        rc = self._lib.veric_ann_add(h, eid, ptr, ctypes.byref(slot))
        if rc != 0:
            raise RuntimeError(f"veric_ann_add failed with code {rc}")
        return int(slot.value)

    def add_batch(self, vectors, ids: Iterable[int] | None = None) -> list[int]:
        h = self._check_open()
        ptr, n, _keep = _to_f32_flat(vectors, self.dim)
        if n == 0:
            if ids is not None and len(list(ids)) != 0:
                raise ValueError("ids must be empty when vectors is empty")
            return []
        if ids is None:
            id_list = list(range(n))
        else:
            id_list = [int(x) for x in ids]
            if len(id_list) != n:
                raise ValueError(f"len(ids)={len(id_list)} does not match len(vectors)={n}")
            if any(x < 0 or x > 0xFFFFFFFFFFFFFFFF for x in id_list):
                raise ValueError("All ext_ids must be valid uint64 values")
        id_arr = (ctypes.c_uint64 * n)(*id_list)
        slots_arr = (ctypes.c_uint32 * n)()
        rc = self._lib.veric_ann_add_batch(h, n, id_arr, ptr, slots_arr)
        if rc != 0:
            raise RuntimeError(f"veric_ann_add_batch failed with code {rc}")
        return [int(slots_arr[i]) for i in range(n)]

    def delete(self, slot: int) -> None:
        h = self._check_open()
        s = int(slot)
        if s < 0 or s >= self.allocated_slots:
            raise ValueError(f"slot out of range [0, {self.allocated_slots}): {s}")
        rc = self._lib.veric_ann_delete_slot(h, s)
        if rc != 0:
            raise RuntimeError(f"veric_ann_delete_slot({s}) failed with code {rc}")

    def sync(self) -> None:
        h = self._check_open()
        rc = self._lib.veric_ann_sync(h)
        if rc != 0:
            raise RuntimeError(f"veric_ann_sync failed with code {rc}")

    def _validate_k_ef(self, k: int, ef: int) -> tuple[int, int]:
        ki, efi = int(k), int(ef)
        if ki < 0 or ki > 0x7FFFFFFF:
            raise ValueError(f"k must be >= 0, got {ki}")
        if efi <= 0 or efi > 0x7FFFFFFF:
            raise ValueError(f"ef must be >= 1, got {efi}")
        return ki, efi

    def search(self, query, k: int = 10, ef: int = 64) -> tuple[list[int], list[float]]:
        h = self._check_open()
        ki, efi = self._validate_k_ef(k, ef)
        ptr, n, _keep = _to_f32_flat(query, self.dim)
        if n != 1:
            raise ValueError(f"search() expects a single query vector (n=1), got n={n}")
        if ki == 0:
            return [], []
        ids_out = (ctypes.c_uint64 * ki)()
        dists_out = (ctypes.c_float * ki)()
        cnt = ctypes.c_uint32(0)
        rc = self._lib.veric_ann_search(h, ptr, ki, efi, ids_out, dists_out, ctypes.byref(cnt))
        if rc != 0:
            raise RuntimeError(f"veric_ann_search failed with code {rc}")
        c = min(int(cnt.value), ki)
        return [int(ids_out[i]) for i in range(c)], [float(dists_out[i]) for i in range(c)]

    def search_fp32(self, query, k: int = 10, ef: int = 64) -> tuple[list[int], list[float]]:
        """Paired exact-FP32 MERIT graph baseline search (same graph, no SQ8 traversal)."""
        h = self._check_open()
        ki, efi = self._validate_k_ef(k, ef)
        ptr, n, _keep = _to_f32_flat(query, self.dim)
        if n != 1:
            raise ValueError(f"search_fp32() expects a single query vector (n=1), got n={n}")
        if ki == 0:
            return [], []
        ids_out = (ctypes.c_uint64 * ki)()
        dists_out = (ctypes.c_float * ki)()
        cnt = ctypes.c_uint32(0)
        rc = self._lib.veric_ann_search_fp32(h, ptr, ki, efi, ids_out, dists_out, ctypes.byref(cnt))
        if rc != 0:
            raise RuntimeError(f"veric_ann_search_fp32 failed with code {rc}")
        c = min(int(cnt.value), ki)
        return [int(ids_out[i]) for i in range(c)], [float(dists_out[i]) for i in range(c)]

    def search_batch(self, queries, k: int = 10, ef: int = 64) -> tuple[list[list[int]], list[list[float]]]:
        """Lock-free OpenMP multi-core READ-ONLY batch search on a quiescent index (TSan 0 races)."""
        h = self._check_open()
        ki, efi = self._validate_k_ef(k, ef)
        ptr, nq, _keep = _to_f32_flat(queries, self.dim)
        if nq == 0:
            return [], []
        if ki == 0:
            return [[] for _ in range(nq)], [[] for _ in range(nq)]
        ids_out = (ctypes.c_uint64 * (nq * ki))()
        dists_out = (ctypes.c_float * (nq * ki))()
        cnts = (ctypes.c_uint32 * nq)()
        rc = self._lib.veric_ann_search_batch(h, nq, ptr, ki, efi, ids_out, dists_out, cnts)
        if rc != 0:
            raise RuntimeError(f"veric_ann_search_batch failed with code {rc}")
        all_ids, all_dists = [], []
        for qi in range(nq):
            c = min(int(cnts[qi]), ki)
            base = qi * ki
            all_ids.append([int(ids_out[base + j]) for j in range(c)])
            all_dists.append([float(dists_out[base + j]) for j in range(c)])
        return all_ids, all_dists


if __name__ == "__main__":
    import random
    rng = random.Random(20261209)
    D, N = 768, 256
    with VeriRouteIndex(dim=D, initial_capacity=N, max_deg=16, ef_construction=32, use_fwht=True) as idx:
        if idx.rot_dim != 768:
            raise RuntimeError(f"Expected zero-padding dim_rot=768, got {idx.rot_dim}")
        vecs = [[rng.gauss(0.0, 1.0) + (15.0 if j < 3 else 0.0) for j in range(D)] for _ in range(N)]
        slots = idx.add_batch(vecs, ids=range(1000, 1000 + N))
        idx.sync()
        mem = idx.memory_bytes()
        if mem["total_resident_bytes"] <= mem["fp32_vectors_bytes"] + mem["sq8_codes_bytes"]:
            raise RuntimeError(f"Unexpected memory accounting: {mem}")
        # Delete half in place (zero rebuild, zero stale IDs)
        deleted_ids = set()
        for i in range(0, N, 2):
            idx.delete(slots[i])
            deleted_ids.add(1000 + i)
        if idx.live_count != N // 2:
            raise RuntimeError(f"Expected live_count={N // 2}, got {idx.live_count}")
        # Reuse 32 slots with O(D) incremental SQ8 sync (zero slot growth!)
        for i in range(32):
            idx.add([rng.gauss(0.0, 1.0) for _ in range(D)], ext_id=9000 + i)
        if idx.allocated_slots != N:
            raise RuntimeError(f"Expected 0 slot growth ({N}), got {idx.allocated_slots}")
        ids_b, _ = idx.search_batch(vecs[:16], k=5, ef=32)
        for row in ids_b:
            if set(row) & deleted_ids:
                raise RuntimeError(f"Stale deleted ID returned: {set(row) & deleted_ids}")
        # Negative FFI validation tests (must raise ValueError EVEN under `python3 -O`!)
        bad_cases = [
            lambda: VeriRouteIndex(dim=0),
            lambda: VeriRouteIndex(dim=32769),
            lambda: VeriRouteIndex(dim=32769, use_fwht=True),
            lambda: idx.add([0.0] * (D - 1), ext_id=1),
            lambda: idx.add_batch(vecs[:4], ids=[1, 2]),
            lambda: idx.search([0.0] * (D + 1), k=5, ef=16),
            lambda: idx.search(vecs[0], k=-1, ef=16),
            lambda: idx.delete(-1),
            lambda: idx.delete(N + 5),
        ]
        for ci, fn in enumerate(bad_cases):
            try:
                fn()
            except ValueError:
                continue
            raise RuntimeError(f"Negative FFI case #{ci} failed to raise ValueError!")
        print(
            f"VeriRouteIndex Python self-test PASSED (safe under -O) | dim_rot={idx.rot_dim} | "
            f"live={idx.live_count} | slots={idx.allocated_slots} | sat={idx.saturation_ratio:.4f} | "
            f"mem_total={mem['total_resident_bytes']:,}B | stale=0"
        )
