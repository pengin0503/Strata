#!/usr/bin/env python3
"""
tools/strata_startup_cache.py - Cross-platform (Windows 11 + Linux) startup metadata cache for Strata.

Inspired by sasasin/Strata#1 (8.3s Control startup savings).
Standard-library only (Python 3.8+).

Caches:
  1. GGUF v2/v3 header metadata (arch, vocab_size, context_length, tensor_count, kv_count)
     parsed directly from the binary header without reading tensor weights, keyed by
     (canonical_file_path, file_size, mtime_ns).
  2. Streaming SHA-256 verification digests, keyed by (canonical_file_path, file_size, mtime_ns).
  3. TTL-based GPU probe (rocminfo / hipInfo) results.

Cache file location:
  - Windows: %LOCALAPPDATA%\\Strata\\startup_cache.json
  - Linux/POSIX: $XDG_CACHE_HOME/strata/startup_cache.json or ~/.cache/strata/startup_cache.json
  - Overridable via STRATA_STARTUP_CACHE env var or --cache-path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

CACHE_SCHEMA_VERSION = 1
DEFAULT_GPU_PROBE_TTL_S = 3600.0

# GGUF value type enum (https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCT_FMT: Dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

_SCALAR_BYTE_SIZE: Dict[int, int] = {
    k: struct.calcsize(v) for k, v in _SCALAR_STRUCT_FMT.items()
}


def default_cache_path() -> Path:
    env_override = os.environ.get("STRATA_STARTUP_CACHE")
    if env_override:
        return Path(env_override).expanduser()
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "Strata" / "startup_cache.json"
        return Path.home() / "AppData" / "Local" / "Strata" / "startup_cache.json"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "strata" / "startup_cache.json"


def _canonical_path(path: os.PathLike[str] | str) -> str:
    return str(Path(path).expanduser().resolve())


def _file_stat_key(path: os.PathLike[str] | str) -> Tuple[str, int, int]:
    canon = _canonical_path(path)
    st = os.stat(canon)
    return canon, int(st.st_size), int(st.st_mtime_ns)


def _read_exact(f: Any, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF reading GGUF header (wanted {n} bytes, got {len(buf)})")
    return buf


def _read_gguf_string(f: Any) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    raw = _read_exact(f, length)
    return raw.decode("utf-8", errors="replace")


def _skip_gguf_value(f: Any, vtype: int) -> None:
    if vtype in _SCALAR_BYTE_SIZE:
        f.seek(_SCALAR_BYTE_SIZE[vtype], os.SEEK_CUR)
    elif vtype == GGUF_TYPE_STRING:
        (length,) = struct.unpack("<Q", _read_exact(f, 8))
        f.seek(length, os.SEEK_CUR)
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in _SCALAR_BYTE_SIZE:
            f.seek(count * _SCALAR_BYTE_SIZE[elem_type], os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_gguf_value(f, elem_type)
    else:
        raise ValueError(f"Unsupported GGUF value type: {vtype}")


def _read_gguf_scalar_or_string(f: Any, vtype: int) -> Any:
    if vtype in _SCALAR_STRUCT_FMT:
        fmt = _SCALAR_STRUCT_FMT[vtype]
        return struct.unpack(fmt, _read_exact(f, _SCALAR_BYTE_SIZE[vtype]))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_string(f)
    raise ValueError(f"Not a scalar/string GGUF type: {vtype}")


def parse_gguf_header(path: os.PathLike[str] | str) -> Dict[str, Any]:
    """
    Fast GGUF v2/v3 header metadata parser that never reads tensor weights.
    Returns dict with: version, arch, vocab_size, context_length, tensor_count, kv_count, header_bytes.
    """
    canon = _canonical_path(path)
    with open(canon, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic {magic!r} in {canon}")
        (version,) = struct.unpack("<I", _read_exact(f, 4))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {canon}")
        tensor_count, kv_count = struct.unpack("<QQ", _read_exact(f, 16))

        arch: Optional[str] = None
        vocab_size: Optional[int] = None
        context_length: Optional[int] = None
        tokenizer_tokens_len: Optional[int] = None
        pending_vocab: Dict[str, int] = {}
        pending_ctx: Dict[str, int] = {}

        for _ in range(kv_count):
            key = _read_gguf_string(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))

            if key == "general.architecture" and vtype == GGUF_TYPE_STRING:
                arch = _read_gguf_string(f)
            elif key.endswith(".vocab_size") and vtype in _SCALAR_STRUCT_FMT:
                val = int(_read_gguf_scalar_or_string(f, vtype))
                pending_vocab[key] = val
            elif key.endswith(".context_length") and vtype in _SCALAR_STRUCT_FMT:
                val = int(_read_gguf_scalar_or_string(f, vtype))
                pending_ctx[key] = val
            elif key == "tokenizer.ggml.tokens" and vtype == GGUF_TYPE_ARRAY:
                elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
                tokenizer_tokens_len = int(count)
                if elem_type in _SCALAR_BYTE_SIZE:
                    f.seek(count * _SCALAR_BYTE_SIZE[elem_type], os.SEEK_CUR)
                else:
                    for _ in range(count):
                        _skip_gguf_value(f, elem_type)
            else:
                _skip_gguf_value(f, vtype)

        header_bytes = f.tell()

    if arch is not None:
        vocab_size = pending_vocab.get(f"{arch}.vocab_size")
        context_length = pending_ctx.get(f"{arch}.context_length")
    if vocab_size is None and pending_vocab:
        vocab_size = next(iter(pending_vocab.values()))
    if vocab_size is None:
        vocab_size = tokenizer_tokens_len
    if context_length is None and pending_ctx:
        context_length = next(iter(pending_ctx.values()))

    return {
        "version": int(version),
        "arch": arch or "unknown",
        "vocab_size": vocab_size,
        "context_length": context_length,
        "tensor_count": int(tensor_count),
        "kv_count": int(kv_count),
        "header_bytes": int(header_bytes),
    }


def compute_sha256(path: os.PathLike[str] | str, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def probe_gpu_live(timeout_s: float = 10.0) -> Dict[str, Any]:
    """Run rocminfo or hipInfo (whichever is available) and extract gfx architectures."""
    tool = shutil.which("rocminfo") or shutil.which("hipInfo")
    if tool is None:
        return {"tool": None, "gpus": [], "raw_ok": False}
    try:
        proc = subprocess.run(
            [tool],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        text = proc.stdout or ""
        arches = sorted(set(re.findall(r"\bgfx[0-9a-fA-F]{3,4}\b", text)))
        return {
            "tool": os.path.basename(tool),
            "gpus": arches,
            "raw_ok": proc.returncode == 0,
        }
    except Exception as exc:
        return {"tool": os.path.basename(tool), "gpus": [], "raw_ok": False, "error": str(exc)}


class StartupCache:
    """JSON-backed startup metadata cache with atomic persistence."""

    def __init__(self, cache_path: Optional[os.PathLike[str] | str] = None) -> None:
        self.path = Path(cache_path) if cache_path is not None else default_cache_path()
        self.data: Dict[str, Any] = self._load()

    def _empty(self) -> Dict[str, Any]:
        return {
            "schema_version": CACHE_SCHEMA_VERSION,
            "gguf": {},
            "sha256": {},
            "gpu_probe": None,
        }

    def _load(self) -> Dict[str, Any]:
        if not self.path.exists():
            return self._empty()
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            if not isinstance(obj, dict) or obj.get("schema_version") != CACHE_SCHEMA_VERSION:
                return self._empty()
            obj.setdefault("gguf", {})
            obj.setdefault("sha256", {})
            obj.setdefault("gpu_probe", None)
            return obj
        except Exception:
            return self._empty()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".startup_cache_", suffix=".tmp", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, self.path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def get_gguf_metadata(self, file_path: os.PathLike[str] | str) -> Tuple[Dict[str, Any], bool]:
        canon, size, mtime_ns = _file_stat_key(file_path)
        entry = self.data["gguf"].get(canon)
        if (
            isinstance(entry, dict)
            and entry.get("file_size") == size
            and entry.get("mtime_ns") == mtime_ns
            and isinstance(entry.get("metadata"), dict)
        ):
            return dict(entry["metadata"]), True

        meta = parse_gguf_header(canon)
        self.data["gguf"][canon] = {
            "file_size": size,
            "mtime_ns": mtime_ns,
            "metadata": meta,
        }
        self.save()
        return meta, False

    def get_sha256(self, file_path: os.PathLike[str] | str) -> Tuple[str, bool]:
        canon, size, mtime_ns = _file_stat_key(file_path)
        entry = self.data["sha256"].get(canon)
        if (
            isinstance(entry, dict)
            and entry.get("file_size") == size
            and entry.get("mtime_ns") == mtime_ns
            and isinstance(entry.get("sha256"), str)
        ):
            return entry["sha256"], True

        digest = compute_sha256(canon)
        self.data["sha256"][canon] = {
            "file_size": size,
            "mtime_ns": mtime_ns,
            "sha256": digest,
        }
        self.save()
        return digest, False

    def get_gpu_probe(
        self,
        ttl_s: float = DEFAULT_GPU_PROBE_TTL_S,
        probe_fn: Callable[[], Dict[str, Any]] = probe_gpu_live,
        now_fn: Callable[[], float] = time.time,
    ) -> Tuple[Dict[str, Any], bool]:
        now = float(now_fn())
        entry = self.data.get("gpu_probe")
        if (
            isinstance(entry, dict)
            and isinstance(entry.get("timestamp"), (int, float))
            and (now - float(entry["timestamp"])) < ttl_s
            and isinstance(entry.get("result"), dict)
        ):
            return dict(entry["result"]), True

        res = probe_fn()
        self.data["gpu_probe"] = {
            "timestamp": now,
            "ttl_s": float(ttl_s),
            "result": res,
        }
        self.save()
        return res, False


# ---- Self-test helpers ----

def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf_v3(
    path: Path,
    arch: str = "qwen3moe",
    vocab_size: int = 151936,
    context_length: int = 40960,
    tensor_count: int = 512,
    extra_kv_count: int = 400,
    payload_bytes: int = 8 * 1024 * 1024,
) -> None:
    """Write a valid GGUF v3 file with metadata header + large dummy tensor payload."""
    kvs: List[bytes] = []

    def add_str(k: str, v: str) -> None:
        kvs.append(_pack_gguf_str(k) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_gguf_str(v))

    def add_u32(k: str, v: int) -> None:
        kvs.append(_pack_gguf_str(k) + struct.pack("<II", GGUF_TYPE_UINT32, v))

    def add_f32_array(k: str, n: int) -> None:
        kvs.append(
            _pack_gguf_str(k)
            + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_FLOAT32, n)
            + (b"\x00\x00\x80\x3f" * n)
        )

    add_str("general.architecture", arch)
    add_str("general.name", "Strata-Test-Synthetic")
    add_u32(f"{arch}.vocab_size", vocab_size)
    add_u32(f"{arch}.context_length", context_length)
    add_f32_array("tokenizer.ggml.scores", 2048)
    for i in range(extra_kv_count):
        add_u32(f"test.meta_{i}", i)

    header = b"GGUF" + struct.pack("<IQQ", 3, tensor_count, len(kvs)) + b"".join(kvs)
    with open(path, "wb") as f:
        f.write(header)
        # Write dummy tensor weights payload without needing to parse it during header read
        chunk = b"\x5a" * (1024 * 1024)
        remaining = payload_bytes
        while remaining > 0:
            n = min(remaining, len(chunk))
            f.write(chunk[:n])
            remaining -= n


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="strata_startup_cache_test_") as td:
        tmp = Path(td)
        cache_file = tmp / "startup_cache.json"
        gguf_file = tmp / "model_test.gguf"

        _write_synthetic_gguf_v3(
            gguf_file,
            arch="qwen3moe",
            vocab_size=151936,
            context_length=40960,
            tensor_count=512,
            extra_kv_count=400,
            payload_bytes=8 * 1024 * 1024,
        )
        file_size = gguf_file.stat().st_size

        cache = StartupCache(cache_file)

        # 1. Cold GGUF v3 header parse (must not read 8 MiB payload)
        t0 = time.perf_counter()
        meta_cold, hit_cold = cache.get_gguf_metadata(gguf_file)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        assert not hit_cold, "Expected cache miss on cold GGUF parse"
        assert meta_cold["version"] == 3
        assert meta_cold["arch"] == "qwen3moe"
        assert meta_cold["vocab_size"] == 151936
        assert meta_cold["context_length"] == 40960
        assert meta_cold["tensor_count"] == 512
        assert meta_cold["kv_count"] == 405
        assert meta_cold["header_bytes"] < 64 * 1024, (
            f"Header read too many bytes: {meta_cold['header_bytes']} vs file {file_size}"
        )

        # 2. Warm GGUF cache hit (including reload from disk)
        cache_reloaded = StartupCache(cache_file)
        t1 = time.perf_counter()
        meta_warm, hit_warm = cache_reloaded.get_gguf_metadata(gguf_file)
        warm_ms = (time.perf_counter() - t1) * 1000.0
        assert hit_warm, "Expected cache hit on warm GGUF lookup"
        assert meta_warm == meta_cold
        gguf_speedup = cold_ms / max(warm_ms, 1e-6)

        # 3. Automatic invalidation on mtime_ns change
        st = gguf_file.stat()
        os.utime(gguf_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
        meta_mtime, hit_mtime = cache_reloaded.get_gguf_metadata(gguf_file)
        assert not hit_mtime, "Expected cache miss after mtime_ns change"
        assert meta_mtime == meta_cold

        # 4. Automatic invalidation on file_size change
        _write_synthetic_gguf_v3(
            gguf_file,
            arch="qwen3moe",
            vocab_size=152064,
            context_length=65536,
            tensor_count=516,
            extra_kv_count=400,
            payload_bytes=8 * 1024 * 1024 + 4096,
        )
        meta_size, hit_size = cache_reloaded.get_gguf_metadata(gguf_file)
        assert not hit_size, "Expected cache miss after file_size change"
        assert meta_size["vocab_size"] == 152064
        assert meta_size["context_length"] == 65536
        assert meta_size["tensor_count"] == 516

        # 5. SHA-256 cache cold -> warm hit -> invalidation on edit
        t2 = time.perf_counter()
        sha_cold, sha_hit_cold = cache_reloaded.get_sha256(gguf_file)
        sha_cold_ms = (time.perf_counter() - t2) * 1000.0
        assert not sha_hit_cold, "Expected cache miss on cold SHA-256"
        assert len(sha_cold) == 64

        t3 = time.perf_counter()
        sha_warm, sha_hit_warm = cache_reloaded.get_sha256(gguf_file)
        sha_warm_ms = (time.perf_counter() - t3) * 1000.0
        assert sha_hit_warm, "Expected cache hit on warm SHA-256"
        assert sha_warm == sha_cold
        sha_speedup = sha_cold_ms / max(sha_warm_ms, 1e-6)

        with open(gguf_file, "ab") as f:
            f.write(b"delta")
        sha_after, sha_hit_after = cache_reloaded.get_sha256(gguf_file)
        assert not sha_hit_after, "Expected cache miss on SHA-256 after file modification"
        assert sha_after != sha_cold
        assert sha_after == compute_sha256(gguf_file)

        # 6. TTL-based GPU probe cache hit and expiry
        probe_calls = {"n": 0}
        fake_now = {"t": 1000.0}

        def mock_probe() -> Dict[str, Any]:
            probe_calls["n"] += 1
            return {"tool": "rocminfo", "gpus": ["gfx1101"], "raw_ok": True}

        g1, g_hit1 = cache_reloaded.get_gpu_probe(ttl_s=60.0, probe_fn=mock_probe, now_fn=lambda: fake_now["t"])
        assert not g_hit1 and probe_calls["n"] == 1 and g1["gpus"] == ["gfx1101"]

        fake_now["t"] = 1030.0
        g2, g_hit2 = cache_reloaded.get_gpu_probe(ttl_s=60.0, probe_fn=mock_probe, now_fn=lambda: fake_now["t"])
        assert g_hit2 and probe_calls["n"] == 1 and g2["gpus"] == ["gfx1101"]

        fake_now["t"] = 1061.0
        g3, g_hit3 = cache_reloaded.get_gpu_probe(ttl_s=60.0, probe_fn=mock_probe, now_fn=lambda: fake_now["t"])
        assert not g_hit3 and probe_calls["n"] == 2 and g3["gpus"] == ["gfx1101"]

        print("[PASS] GGUF v3 fast header parse: "
              f"arch={meta_cold['arch']} vocab={meta_cold['vocab_size']} "
              f"ctx={meta_cold['context_length']} tensors={meta_cold['tensor_count']} "
              f"kvs={meta_cold['kv_count']} header_bytes={meta_cold['header_bytes']}/{file_size}")
        print(f"[PASS] GGUF cache speedup: cold={cold_ms:.3f}ms warm={warm_ms:.3f}ms ({gguf_speedup:.1f}x)")
        print("[PASS] GGUF invalidation: mtime_ns change -> miss; file_size change -> miss + updated metadata")
        print(f"[PASS] SHA-256 cache speedup: cold={sha_cold_ms:.3f}ms warm={sha_warm_ms:.3f}ms ({sha_speedup:.1f}x); "
              f"invalidation verified (digest changed)")
        print("[PASS] GPU probe TTL cache: cold=miss -> +30s=hit -> +61s=miss (calls=2)")
        print("ALL strata_startup_cache.py SELF-TESTS PASSED")
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Strata startup metadata cache utility")
    parser.add_argument("--cache-path", type=str, default=None, help="Override cache JSON file path")
    parser.add_argument("--gguf", type=str, default=None, help="Print cached/parsed GGUF header metadata")
    parser.add_argument("--sha256", type=str, default=None, help="Print cached/computed SHA-256 digest")
    parser.add_argument("--gpu-probe", action="store_true", help="Print cached/probed GPU arch info")
    parser.add_argument("--gpu-ttl", type=float, default=DEFAULT_GPU_PROBE_TTL_S, help="GPU probe TTL in seconds")
    parser.add_argument("--self-test", action="store_true", help="Run built-in verification self-test")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    cache = StartupCache(args.cache_path)
    out: Dict[str, Any] = {"cache_path": str(cache.path)}
    if args.gguf:
        meta, hit = cache.get_gguf_metadata(args.gguf)
        out["gguf"] = {"cache_hit": hit, "metadata": meta}
    if args.sha256:
        digest, hit = cache.get_sha256(args.sha256)
        out["sha256"] = {"cache_hit": hit, "digest": digest}
    if args.gpu_probe:
        probe, hit = cache.get_gpu_probe(ttl_s=args.gpu_ttl)
        out["gpu_probe"] = {"cache_hit": hit, "result": probe}
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
