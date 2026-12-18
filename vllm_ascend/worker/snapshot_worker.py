# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental same-process device detach, explicitly selected via --worker-cls.

Only a quiescent, exclusive, single-host deployment is supported. The external
observer owns device accounting. Each launch needs a fresh private directory.
"""

import ctypes
import hashlib
import os
import time
from pathlib import Path

from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.worker.worker import NPUWorker

_Exchange = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p
)


class _Coordinator:
    def __init__(self, path: str, width: int, rank: int):
        self.root = Path(path)
        info = self.root.stat()
        if not self.root.is_absolute() or info.st_uid != os.geteuid() or info.st_mode & 0o077 or self.root.is_symlink():
            raise ValueError("snapshot_directory must be private, owned by this user and absolute")
        if (
            not 0 <= rank < width
            or not (self.root / "ok").is_file()
            or not (self.root / "recheck-v1").is_file()
            or (self.root / "ready-1").exists()
        ):
            raise ValueError("snapshot requires a fresh observer and one local worker per rank")
        (self.root / f"participant-{rank}").touch(exist_ok=False)
        self.rank = rank
        self.width = width
        self.sequence = 0

    def wait(self, paths: list[Path]) -> None:
        deadline = time.monotonic() + 180
        while True:
            if (self.root / "failed").exists() or time.monotonic() >= deadline:
                raise RuntimeError("device snapshot coordination failed")
            if all(p.is_file() for p in paths):
                return
            time.sleep(0.01)

    def barrier(self, phase: str) -> None:
        if self.width == 1:
            return
        paths = [self.root / f"{phase}-{self.sequence}-{rank}" for rank in range(self.width)]
        paths[self.rank].touch(exist_ok=False)
        self.wait(paths)

    def release(self) -> None:
        (self.root / f"closed-{self.sequence}-{self.rank}").touch(exist_ok=False)
        self.wait([self.root / f"ready-{self.sequence}"])

    def reclaim(self) -> None:
        # A ready marker only proves the earlier sleep completed. Request
        # another physical check after the scheduler has recalled the loan.
        (self.root / f"recall-{self.sequence}-{self.rank}").touch(exist_ok=False)
        self.wait([self.root / f"returned-{self.sequence}"])

    def exchange(self, key, rank, size, buf, n, _):
        # Never propagate a Python exception across the callback boundary.
        try:
            if not key or rank >= size or size > self.width or not buf or not 1 <= n <= 16384:
                return 1
            dest = self.root / f"root-{self.sequence}-{hashlib.sha256(key).hexdigest()}"
            if rank == 0:
                tmp = dest.with_suffix(".part")
                with tmp.open("xb") as f:
                    f.write(ctypes.string_at(buf, n))
                tmp.rename(dest)
            else:
                self.wait([dest])
                data = dest.read_bytes()
                if len(data) != n:
                    return 1
                ctypes.memmove(buf, data, n)
            return 0
        except Exception:
            return 1


class SnapshotWorker(NPUWorker):
    """Use the platform allocator only for KV discard and deferred KV resume."""

    _stage = "active"
    _needs_weights = False

    def init_device(self):
        rl = get_ascend_config().rl_config
        pc = self.parallel_config
        if not (rl.enabled and rl.sleep_mode_extra_cleanup and rl.snapshot_directory):
            raise ValueError("snapshot requires rl_config.enabled, sleep_mode_extra_cleanup and snapshot_directory")
        if pc.pipeline_parallel_size != 1 or self.vllm_config.kv_transfer_config is not None:
            raise ValueError("snapshot does not support pipeline parallelism or external KV transfers")
        tp = pc.tensor_parallel_size
        width = tp * pc.data_parallel_size
        self._control = _Coordinator(rl.snapshot_directory, width, pc.data_parallel_rank * tp + self.rank % tp)
        self._hal = ctypes.CDLL("libascend_hal.so")
        self._acl = ctypes.CDLL("libascendcl.so")
        self._rt = ctypes.CDLL("libruntime.so")
        self._comm = ctypes.CDLL("libhcomm.so") if width > 1 else None
        for lib, names in [
            (self._hal, ("halProcessResDetach", "halSnapshotSetDiscardRanges")),
            (self._rt, ("rtSnapShotProcessDetach",)),
            (self._acl, tuple("aclrtSnapShotProcess" + s for s in ("Lock", "Backup", "Restore", "Unlock"))),
        ]:
            for name in names:
                getattr(lib, name)
        if self._comm:
            for name in ("HcommSnapshotDetach", "HcommSnapshotRestore"):
                getattr(self._comm, name)
            self._call(self._comm.HcommSnapshotEnable)
        super().init_device()

    def _call(self, fn, *args):
        rc = fn(*args)
        if rc:
            raise RuntimeError(f"{fn.__name__} failed with {rc}")

    def _discard_ranges(self):
        model = self.get_model()
        rewrite = self._discardable_parameters(model)
        draft = self.get_draft_model()
        # reload_weights rewrites the target only. Never skip a buffer alias.
        if draft is not None:
            rewrite.difference_update(p.untyped_storage().data_ptr() for p in draft.parameters())
        for module in (model, draft):
            if module is not None:
                rewrite.difference_update(b.untyped_storage().data_ptr() for b in module.buffers())
        stores = {}
        for p in model.parameters():
            if p.device.type == "npu":
                storage = p.untyped_storage()
                if storage.data_ptr() in rewrite and storage.nbytes():
                    stores[storage.data_ptr()] = storage.nbytes()
        return sorted(stores.items())

    def sleep(self, level: int = 1) -> None:
        if self._stage != "active" or level not in (1, 2) or self._kv_cache_suspended:
            raise RuntimeError("invalid snapshot sleep transition")
        spans = self._discard_ranges() if level == 2 else []
        _ = self.sleep_mode_backend
        self.synchronize_device()
        self._control.sequence += 1
        self._stage = "failed"
        try:
            self._control.barrier("quiet")
            super().discard(("kv_cache",))
            self.synchronize_device()
            if self._comm:
                count = ctypes.c_uint32()
                self._call(self._comm.HcommSnapshotDetach, ctypes.byref(count))
                self.synchronize_device()
                self._control.barrier("disconnected")
            self._call(self._acl.aclrtSnapShotProcessLock, os.getpid(), None)
            if spans:
                ranges = ((ctypes.c_uint64 * 2) * len(spans))(*spans)
                self._call(self._hal.halSnapshotSetDiscardRanges, ranges, len(spans))
            self._full = (ctypes.c_uint32 * 16)(1)
            self._call(self._acl.aclrtSnapShotProcessBackup, os.getpid(), ctypes.byref(self._full))
            self._control.barrier("backed")
            image = ctypes.c_uint64()
            self._call(self._rt.rtSnapShotProcessDetach, ctypes.byref(image))
            logger.info(
                "Snapshot detached pid=%d sequence=%d image_bytes=%d discarded_bytes=%d",
                os.getpid(),
                self._control.sequence,
                image.value,
                sum(length for _, length in spans),
            )
            self._control.release()
        except Exception:
            (self._control.root / "failed").touch()
            raise
        self._needs_weights = bool(spans)
        self._stage = "asleep"

    def _restore(self):
        self._control.reclaim()
        self._call(self._acl.aclrtSnapShotProcessRestore, os.getpid(), ctypes.byref(self._full))
        self._call(self._acl.aclrtSnapShotProcessUnlock, os.getpid(), None)
        if self._comm:
            self._control.barrier("restored")
            self._call(self._comm.HcommSnapshotRestore, _Exchange(self._control.exchange), None)
            self._control.barrier("connected")
            if self._control.rank == 0:
                for path in self._control.root.glob(f"root-{self._control.sequence}-*"):
                    path.unlink()

    def wake_up(self, tags: list[str] | None = None) -> None:
        requested = set(("weights", "kv_cache") if tags is None else tags)
        if not requested or requested - {"weights", "kv_cache"} or self._stage not in ("asleep", "weights"):
            raise RuntimeError("invalid snapshot wake transition")
        if (self._stage == "asleep") != ("weights" in requested):
            raise RuntimeError("restore weights once before KV")
        if "kv_cache" in requested and self._needs_weights:
            raise RuntimeError("restore weights, complete a weight update, then restore KV")
        self._stage = "failed"
        try:
            if "weights" in requested:
                self._restore()
            if "kv_cache" in requested:
                super().wake_up(["kv_cache"])
        except Exception:
            (self._control.root / "failed").touch()
            raise
        self._stage = "active" if "kv_cache" in requested else "weights"

    def reload_weights(self, *args, **kwargs) -> None:
        if self._stage not in ("weights", "active"):
            raise RuntimeError("device is unavailable for weight reload")
        super().reload_weights(*args, **kwargs)
        self._needs_weights = False

    def finish_weight_update(self) -> None:
        if self._stage not in ("weights", "active"):
            raise RuntimeError("device is unavailable for weight update")
        super().finish_weight_update()
        self._needs_weights = False
