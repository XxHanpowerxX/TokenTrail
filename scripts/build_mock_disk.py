#!/usr/bin/env python3
"""Component 2: Hide PoC slot files + deleted-file cases inside random data (fake disk image)
and output a ground-truth placement manifest for scoring the carver.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import shutil
import struct
import sys
from pathlib import Path

# =========================================================================== #
# EDITABLE CONFIGURATION VARIABLES                                            #
# =========================================================================== #
REPO_ROOT = Path(__file__).resolve().parent.parent

# TEMPORARY LINK: Points to Component 1's generated slot files by default.
# When the real PoC .bin files arrive, change this to: REPO_ROOT / "poc"
SLOT_SOURCE_DIR = REPO_ROOT / "work" / "mock_poc"

# Glob pattern relative to SLOT_SOURCE_DIR used to locate the 16 slot binaries
SLOT_GLOB_PATTERN = "runs/*/slots/*.bin"

# Output directory and filenames for the fake disk image and answer key
OUTPUT_DIR = REPO_ROOT / "work" / "synthetic_disk"
IMAGE_FILENAME = "fake_disk.img"
MANIFEST_FILENAME = "ground_truth_placements.json"

# Disk layout parameters
SECTOR_SIZE = 4096
MIN_NOISE_KB = 32
MAX_NOISE_KB = 96
RANDOM_SEED = 42
# =========================================================================== #

sys.path.insert(0, str(REPO_ROOT / "poc" / "src"))
from parse_state import GGSQ, parse  # noqa: E402


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def add_sector_aligned_noise(
    buf: bytearray, rng: random.Random, min_kb: int, max_kb: int, decoys: list[dict]
) -> None:
    """Pad buffer to 4KB sector boundary, add random noise, and plant decoy headers."""
    rem = len(buf) % SECTOR_SIZE
    if rem:
        buf.extend(rng.randbytes(SECTOR_SIZE - rem))

    n_sectors = rng.randint(
        max(1, (min_kb * 1024) // SECTOR_SIZE),
        max(2, (max_kb * 1024) // SECTOR_SIZE),
    )
    start = len(buf)
    buf.extend(rng.randbytes(n_sectors * SECTOR_SIZE))
    end = len(buf)

    if end - start >= 1024:
        # Decoy 1: Stray GGUF header in unallocated noise
        p1 = rng.randint(start + 64, end - 512)
        buf[p1 : p1 + 16] = b"GGUF\x03\x00\x00\x00FAKE_HDR"
        decoys.append({"kind": "decoy_gguf", "offset": p1})

        # Decoy 2: Corrupt ggsq magic with impossible token count
        p2 = rng.randint(p1 + 64, end - 64)
        buf[p2 : p2 + 12] = struct.pack("<III", GGSQ, 4, 0x7FFFFFFF)
        decoys.append({"kind": "decoy_ggsq_corrupt", "offset": p2})


def build_fake_disk(
    source_dir: Path,
    out_dir: Path,
    *,
    seed: int = RANDOM_SEED,
    min_kb: int = MIN_NOISE_KB,
    max_kb: int = MAX_NOISE_KB,
) -> dict:
    pattern = str(source_dir / SLOT_GLOB_PATTERN)
    slot_paths = [Path(p) for p in sorted(glob.glob(pattern))]
    if not slot_paths:
        raise FileNotFoundError(
            f"No slot .bin files found at {pattern}.\n"
            f"Run `python scripts/generate_mock_slots.py` first or update SLOT_SOURCE_DIR."
        )

    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = out_dir / IMAGE_FILENAME
    man_path = out_dir / MANIFEST_FILENAME

    buf = bytearray()
    placements: list[dict] = []
    decoys: list[dict] = []

    # Initial disk noise before first artifact
    add_sector_aligned_noise(buf, rng, min_kb, max_kb, decoys)

    for idx, p in enumerate(slot_paths):
        raw = p.read_bytes()
        st = parse(str(p), want_layers=())
        run_config = p.parent.parent.name
        slot_label = f"{run_config}/{p.name}"

        # Mark every 4th slot file as a deleted-file case (unlinked in unallocated space)
        is_deleted = (idx % 4 == 3)
        case_type = "deleted_unlinked" if is_deleted else "allocated_intact"

        if is_deleted:
            # Prepend a 4KB sector with a 0xE5 deleted directory entry marker + wiped inode metadata
            buf.extend(b"\xE5" + b"DELETED_SLOT_ENTRY\x00" + b"\x00" * (SECTOR_SIZE - 20))

        start_offset = len(buf)
        buf.extend(raw)
        end_offset = len(buf)

        placements.append({
            "id": f"slot-{idx:02d}",
            "slot_label": slot_label,
            "source_file": str(p),
            "case_type": case_type,
            "deleted": is_deleted,
            "offset": start_offset,
            "end_offset": end_offset,
            "size": len(raw),
            "sha256": sha256_bytes(raw),
            "version": st["version"],
            "token_format": st["token_format"],
            "n_tokens": int(len(st["tokens"])),
            "n_token_words": st["n_token_words"],
            "kv_end_offset_rel": st["kv_end_offset"],
        })

        add_sector_aligned_noise(buf, rng, min_kb, max_kb, decoys)

    # Dedicated Deleted-File Case 2: Deleted slot file whose tail KV blocks were overwritten
    # by a newly allocated SQLite DB (header + token list remain recoverable via E1).
    victim = slot_paths[0]
    victim_raw = victim.read_bytes()
    victim_st = parse(str(victim), want_layers=())
    tok_slice_end = 12 + 4 * victim_st["n_token_words"]
    surviving_bytes = victim_raw[: tok_slice_end + 512]  # keep header + tokens + 512B of KV

    del_offset = len(buf)
    buf.extend(surviving_bytes)
    del_end_offset = len(buf)
    # Overwrite remainder of the deleted slot with a new SQLite file header
    buf.extend(b"SQLite format 3\x00" + rng.randbytes(SECTOR_SIZE))

    placements.append({
        "id": f"slot-{len(placements):02d}-deleted-overwritten",
        "slot_label": f"deleted_overwritten/{victim.name}",
        "source_file": str(victim),
        "case_type": "deleted_tail_overwritten",
        "deleted": True,
        "offset": del_offset,
        "end_offset": del_end_offset,
        "size": len(surviving_bytes),
        "original_size": len(victim_raw),
        "sha256": sha256_bytes(surviving_bytes),
        "original_sha256": sha256_bytes(victim_raw),
        "token_slice_sha256": sha256_bytes(victim_raw[:tok_slice_end]),
        "version": victim_st["version"],
        "token_format": victim_st["token_format"],
        "n_tokens": int(len(victim_st["tokens"])),
        "n_token_words": victim_st["n_token_words"],
        "tokens_intact": True,
        "kv_intact": False,
    })

    add_sector_aligned_noise(buf, rng, min_kb, max_kb, decoys)
    img_path.write_bytes(buf)

    model_files: list[str] = []
    models_dir = source_dir / "models"
    if models_dir.is_dir():
        for mp in sorted(models_dir.glob("*.gguf")):
            # Copy lightweight mock GGUFs alongside fake_disk.img; keep multi-GB real models in place
            if mp.stat().st_size <= 50 * 1024 * 1024:
                dest = out_dir / mp.name
                shutil.copy2(mp, dest)
                model_files.append(str(dest))
            else:
                model_files.append(str(mp))

    manifest = {
        "image_path": str(img_path),
        "image_size": len(buf),
        "image_sha256": sha256_bytes(buf),
        "slot_source_dir": str(source_dir),
        "model_files": model_files,
        "seed": seed,
        "total_placements": len(placements),
        "intact_count": sum(1 for x in placements if x.get("kv_intact", True)),
        "deleted_cases_count": sum(1 for x in placements if x["deleted"]),
        "decoys": decoys,
        "placements": placements,
    }
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir", type=Path, default=SLOT_SOURCE_DIR,
                    help="Root folder containing runs/*/slots/*.bin (default: SLOT_SOURCE_DIR)")
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR,
                    help="Where to write fake_disk.img and ground_truth_placements.json")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = ap.parse_args()

    man = build_fake_disk(args.source_dir, args.out_dir, seed=args.seed)
    print(f"Created fake disk image : {man['image_path']} ({man['image_size']:,} bytes)")
    print(f"Image SHA-256           : {man['image_sha256']}")
    print(f"Embedded slot artifacts : {man['total_placements']} "
          f"({man['intact_count']} full, {man['deleted_cases_count']} deleted cases)")
    print(f"Planted decoy headers   : {len(man['decoys'])}")
    print(f"Placement list written  : {args.out_dir / MANIFEST_FILENAME}")
    if man["model_files"]:
        print(f"Model GGUF available    : {man['model_files'][0]}")
        print("\nNext (TokenTrail):")
        print(f"  python3 -m tokentrail ingest \"{man['image_path']}\" --case mock_test")
        print(f"  python3 -m tokentrail recover --case mock_test --model \"{man['model_files'][0]}\"")
        print("  python3 -m tokentrail report --case mock_test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
