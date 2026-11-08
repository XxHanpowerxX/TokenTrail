#!/usr/bin/env python3
"""Carve ggsq slot files from a disk image using the full structural parser to find
exact byte lengths, recover each artifact, and verify SHA-256 hashes against ground truth.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import mmap
import struct
import sys
from pathlib import Path

from gguf import GGMLQuantizationType

# =========================================================================== #
# EDITABLE CONFIGURATION VARIABLES                                            #
# =========================================================================== #
REPO_ROOT = Path(__file__).resolve().parent.parent

# Default input image and ground-truth manifest (Synthetic Disk Harness)
DEFAULT_IMAGE_PATH = REPO_ROOT / "work" / "synthetic_disk" / "fake_disk.img"
DEFAULT_GT_MANIFEST = REPO_ROOT / "work" / "synthetic_disk" / "ground_truth_placements.json"

# Output directory where carved .bin slot files and verification report are saved
DEFAULT_CARVED_OUT_DIR = REPO_ROOT / "work" / "carved_output"

# Optional glob for real PoC manifests (used when testing Teammate A's real images)
POC_MANIFEST_GLOB = str(REPO_ROOT / "poc" / "runs" / "*" / "manifest.json")
# =========================================================================== #

sys.path.insert(0, str(REPO_ROOT / "poc" / "src"))
from parse_state import GGSQ, LLAMA_TOKEN_NULL, SCKP, parse as full_parse  # noqa: E402

SIG_GGSQ = struct.pack("<I", GGSQ)
MAX_PLAUSIBLE_TOKENS = 4_000_000
MAX_PLAUSIBLE_STREAMS = 256
MAX_PLAUSIBLE_LAYERS = 512
MAX_ROW_BYTES = 16 * 1024 * 1024


def sha256_bytes(b: bytes | memoryview) -> str:
    return hashlib.sha256(b).hexdigest()


class BoundedCursor:
    """Zero-copy binary reader over an mmap/buffer starting at an arbitrary offset."""

    def __init__(self, buf: mmap.mmap | bytes, start: int = 0):
        self.b = buf
        self.start = start
        self.o = start
        self.limit = len(buf)

    def u32(self) -> int:
        if self.o + 4 > self.limit:
            raise ValueError(f"truncated u32 at {self.o}")
        v = struct.unpack_from("<I", self.b, self.o)[0]
        self.o += 4
        return v

    def i32(self) -> int:
        if self.o + 4 > self.limit:
            raise ValueError(f"truncated i32 at {self.o}")
        v = struct.unpack_from("<i", self.b, self.o)[0]
        self.o += 4
        return v

    def u64(self) -> int:
        if self.o + 8 > self.limit:
            raise ValueError(f"truncated u64 at {self.o}")
        v = struct.unpack_from("<Q", self.b, self.o)[0]
        self.o += 8
        return v

    def raw(self, n: int) -> bytes:
        if n < 0 or self.o + n > self.limit:
            raise ValueError(f"truncated slice: need {n} bytes at {self.o}")
        v = self.b[self.o : self.o + n]
        self.o += n
        return v

    def skip(self, n: int) -> None:
        if n < 0 or self.o + n > self.limit:
            raise ValueError(f"truncated skip: need {n} bytes at {self.o}")
        self.o += n


def unpack_tokens_list(words: tuple[int, ...]) -> dict:
    """Decode llama-server's packed server_tokens blob or plain token array."""
    if not words or words[0] != LLAMA_TOKEN_NULL:
        return {"format": "plain", "ids": list(words), "n_media": 0}
    if len(words) < 3:
        raise ValueError("server_tokens blob shorter than 3-word header")
    ver = words[1] & 0xFFFFFFFF
    n = words[2] & 0xFFFFFFFF
    if ver != 1:
        raise ValueError(f"unsupported server_tokens version {ver}")
    if 3 + n > len(words):
        raise ValueError(f"server_tokens claims {n} tokens in {len(words)} words")
    n_media = (words[3 + n] & 0xFFFFFFFF) if (3 + n < len(words)) else 0
    return {"format": f"server_tokens_v{ver}", "ids": list(words[3 : 3 + n]), "n_media": n_media}


def measure_ggsq_slot(mm: mmap.mmap, offset: int, cell_ext: bool = False) -> dict | None:
    """Validate a candidate ggsq header at `offset` and use the full structural layout
    to determine its exact end offset.

    Returns None if the header/token block is a false positive or corrupt decoy.
    Returns a dict with `kv_intact=True` and exact `end_offset` if the full file is intact,
    or `kv_intact=False` with `token_slice_end` if only the header + tokens survived.
    """
    r = BoundedCursor(mm, offset)
    try:
        magic = r.u32()
        ver = r.u32()
        n_tok_words = r.u32()
        if magic != GGSQ or ver != 4 or not (0 <= n_tok_words <= MAX_PLAUSIBLE_TOKENS):
            return None

        raw_words = r.raw(4 * n_tok_words)
        words = struct.unpack(f"<{n_tok_words}i", raw_words) if n_tok_words else ()
        tk = unpack_tokens_list(words)
    except ValueError:
        return None

    token_slice_end = r.o  # Exact end of header + tokens[] (12 + 4 * n_tok_words)

    # Walk the KV cache stream layout to find the exact end of the slot file
    try:
        n_stream = r.u32()
        if not (1 <= n_stream <= MAX_PLAUSIBLE_STREAMS):
            raise ValueError(f"implausible n_stream={n_stream}")

        for _ in range(n_stream):
            cc = r.u32()
            if cc > MAX_PLAUSIBLE_TOKENS:
                raise ValueError(f"implausible cell_count={cc}")
            if cc == 0:
                continue

            for _ in range(cc):
                pos = r.i32()
                ns = r.u32()
                if not (0 <= pos < MAX_PLAUSIBLE_TOKENS) or ns > 64:
                    raise ValueError(f"corrupt cell metadata (pos={pos}, ns={ns})")
                if cell_ext:
                    r.skip(12)
                r.skip(4 * ns)

            v_trans, n_layer, _n_rot_k, _n_rot_v = r.u32(), r.u32(), r.u32(), r.u32()
            if v_trans not in (0, 1) or not (1 <= n_layer <= MAX_PLAUSIBLE_LAYERS):
                raise ValueError(f"corrupt stream config (v_trans={v_trans}, n_layer={n_layer})")

            # K layers: n_layer x { i32 k_type | u64 k_row_bytes | k_row_bytes * cc }
            for _ in range(n_layer):
                kt = r.i32()
                GGMLQuantizationType(kt)  # raises ValueError if invalid enum
                row = r.u64()
                if row == 0 or row > MAX_ROW_BYTES:
                    raise ValueError(f"implausible K row size {row}")
                r.skip(row * cc)

            # V layers
            for _ in range(n_layer):
                vt = r.i32()
                GGMLQuantizationType(vt)
                if not v_trans:
                    row = r.u64()
                    if row == 0 or row > MAX_ROW_BYTES:
                        raise ValueError(f"implausible V row size {row}")
                    r.skip(row * cc)
                else:
                    if vt not in (0, 1):
                        raise ValueError(f"transposed V requires F16/F32, got {vt}")
                    el, ne = r.u32(), r.u32()
                    if el not in (2, 4) or ne == 0 or ne > 65536:
                        raise ValueError(f"implausible transposed V dims el={el}, ne={ne}")
                    r.skip(el * ne * cc)

        exact_end = r.o
        return {
            "offset": offset,
            "end_offset": exact_end,
            "size": exact_end - offset,
            "token_slice_end": token_slice_end,
            "version": ver,
            "token_format": tk["format"],
            "n_tokens": len(tk["ids"]),
            "n_token_words": n_tok_words,
            "tokens_intact": True,
            "kv_intact": True,
        }
    except ValueError as e:
        # Header and server_tokens are valid, but the KV cache was truncated/overwritten
        return {
            "offset": offset,
            "end_offset": token_slice_end,
            "size": token_slice_end - offset,
            "token_slice_end": token_slice_end,
            "version": ver,
            "token_format": tk["format"],
            "n_tokens": len(tk["ids"]),
            "n_token_words": n_tok_words,
            "tokens_intact": True,
            "kv_intact": False,
            "truncation_reason": str(e),
        }


def carve_image(image_path: Path, out_dir: Path) -> list[dict]:
    """Scan raw image for ggsq headers, compute exact lengths, and write carved files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    carved_dir = out_dir / "carved_slots"
    carved_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    with open(image_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            start = 0
            while True:
                hit = mm.find(SIG_GGSQ, start)
                if hit == -1:
                    break

                info = measure_ggsq_slot(mm, hit)
                if info is None:
                    # Reject false positive / corrupt decoy signature and keep scanning
                    start = hit + 4
                    continue

                idx = len(results)
                carve_id = f"carved-{idx:02d}"
                raw_slice = mm[info["offset"] : info["end_offset"]]
                tok_slice = mm[info["offset"] : info["token_slice_end"]]

                suffix = ".slot.bin" if info["kv_intact"] else ".tokens_only.bin"
                dest = carved_dir / f"{carve_id}{suffix}"
                dest.write_bytes(raw_slice)

                info["carve_id"] = carve_id
                info["carved_path"] = str(dest)
                info["sha256"] = sha256_bytes(raw_slice)
                info["token_slice_sha256"] = sha256_bytes(tok_slice)

                # Confirm intact files also pass poc/src/parse_state.py with 0 trailing bytes
                if info["kv_intact"]:
                    st = full_parse(str(dest), want_layers=(0,))
                    info["parse_state_verified"] = (st["trailing_bytes"] == 0)

                results.append(info)
                # Advance past the carved region so internal bytes cannot re-trigger
                start = info["end_offset"]
        finally:
            mm.close()

    return results


def verify_against_synthetic_gt(carved: list[dict], gt_manifest_path: Path) -> bool:
    """Compare carved slots against ground_truth_placements.json (synthetic disk test)."""
    gt = json.loads(gt_manifest_path.read_text(encoding="utf-8"))
    expected_by_offset = {p["offset"]: p for p in gt["placements"]}
    carved_by_offset = {c["offset"]: c for c in carved}

    print(f"\n{'ID':<12} {'Offset':>10} {'Size':>10} {'Tokens':>7} {'KV Intact':>10} {'Hash Match':>12} {'Case Type'}")
    print("-" * 88)

    all_passed = True
    for off, exp in sorted(expected_by_offset.items()):
        got = carved_by_offset.get(off)
        if not got:
            print(f"{exp['id']:<12} {off:>10} {'MISSING':>10} {'-':>7} {'-':>10} {'FAIL':>12} {exp['case_type']}")
            all_passed = False
            continue

        tok_ok = got["n_tokens"] == exp["n_tokens"]
        if exp.get("kv_intact", True):
            hash_ok = (got["sha256"] == exp["sha256"]) and (got["size"] == exp["size"])
        else:
            # For tail-overwritten deleted slots, verify the intact token slice hash
            hash_ok = got["token_slice_sha256"] == exp["token_slice_sha256"]

        passed = tok_ok and hash_ok
        all_passed = all_passed and passed
        status_str = "PASS" if passed else "FAIL"
        print(
            f"{got['carve_id']:<12} {got['offset']:>10} {got['size']:>10} "
            f"{got['n_tokens']:>7} {str(got['kv_intact']):>10} {status_str:>12} {exp['case_type']}"
        )

    extra_offsets = set(carved_by_offset) - set(expected_by_offset)
    if extra_offsets:
        print(f"\nWARNING: False-positive carves at offsets: {sorted(extra_offsets)}")
        all_passed = False

    print("-" * 88)
    print(f"Summary: {len(carved)}/{len(expected_by_offset)} expected artifacts carved | "
          f"Decoys ignored: {len(gt.get('decoys', []))} | Overall: {'PASS' if all_passed else 'FAIL'}")
    return all_passed


def verify_against_poc_hashes(carved: list[dict], manifest_glob: str) -> None:
    """Match carved slot SHA-256 hashes against poc/runs/*/manifest.json (for real captures)."""
    known_hashes: dict[str, str] = {}
    for mp in sorted(glob.glob(manifest_glob)):
        data = json.loads(Path(mp).read_text(encoding="utf-8"))
        run_name = Path(mp).parent.name
        # Support flat or nested sha256 entries in poc/runs/*/manifest.json
        for k, v in data.items():
            if isinstance(v, dict) and "sha256" in v:
                known_hashes[v["sha256"]] = f"{run_name}/{k}"
        for item in data.get("slots", data.get("files", [])) if isinstance(data.get("slots", data.get("files")), list) else []:
            if isinstance(item, dict) and "sha256" in item:
                known_hashes[item["sha256"]] = f"{run_name}/{item.get('file', item.get('name', 'slot'))}"

    if not known_hashes:
        return

    matched = sum(1 for c in carved if c["sha256"] in known_hashes)
    print(f"\nPoC Manifest Hash Check: {matched}/{len(carved)} carved files matched known PoC SHA-256 hashes.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", nargs="?", type=Path, default=DEFAULT_IMAGE_PATH,
                    help="Path to synthetic or real disk/memory image")
    ap.add_argument("--gt", type=Path, default=DEFAULT_GT_MANIFEST,
                    help="Path to ground_truth_placements.json (omit or pass --no-gt for real images)")
    ap.add_argument("--no-gt", action="store_true",
                    help="Skip synthetic placement manifest check (use for real disk captures)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_CARVED_OUT_DIR,
                    help="Directory to write carved .bin files and report.json")
    args = ap.parse_args()

    if not args.image.exists():
        print(f"ERROR: Image not found at {args.image}. Run scripts/build_fake_disk.py first.", file=sys.stderr)
        return 1

    print(f"Scanning image: {args.image} ({args.image.stat().st_size:,} bytes)...")
    carved = carve_image(args.image, args.out_dir)

    report_path = args.out_dir / "carve_report.json"
    report_path.write_text(json.dumps(carved, indent=2), encoding="utf-8")
    print(f"Carved {len(carved)} slot artifacts into {args.out_dir / 'carved_slots'}")

    ok = True
    if not args.no_gt and args.gt and args.gt.exists():
        ok = verify_against_synthetic_gt(carved, args.gt)

    verify_against_poc_hashes(carved, POC_MANIFEST_GLOB)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
