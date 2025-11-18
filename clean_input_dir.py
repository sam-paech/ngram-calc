#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Clean a corpus tree by extracting archives and keeping only files our pipeline will process.

Rules:
- Processable leaf types: .txt, .rtf, .epub, .mobi
- Compressed archives: .zip, .rar, .7z (nested archives supported up to MAX_ARCHIVE_DEPTH)
- Keep only items whose *plain-text* size ≥ MIN_TEXT_BYTES (30 KiB)
- Output layout in cleaned_dir:
  * For an archive with >1 valid leaves: create "<archive_basename>/" folder and save all leaves inside (uncompressed)
  * For an archive with exactly 1 valid leaf: write that single file in place of the archive path (same parent dir)
  * For non-archives: copy (decoded) file to same relative path (filename preserved)
"""

import argparse
import sys
from pathlib import Path

from typing import List, Tuple

# All extraction logic is centralized in process_text.py
from process_text import (
    extract_items_from_path,
    extract_items_from_member,  # not used here directly, but intentionally exported
    PROCESSABLE_EXTS,
    ARCHIVE_EXTS,
    MIN_TEXT_BYTES,
)

# ── Writing helpers ───────────────────────────────────────────────────────────

def _write_bytes_unique(out_path: Path, content: bytes) -> Path:
    """
    Write to out_path; if it exists, append a numeric suffix to avoid clobbering.
    Returns final path.
    """
    candidate = out_path
    if not candidate.exists():
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_bytes(content)
        return candidate

    stem = out_path.stem
    suffix = out_path.suffix
    parent = out_path.parent
    i = 1
    while True:
        candidate = parent / f"{stem}_{i}{suffix}"
        if not candidate.exists():
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(content)
            return candidate
        i += 1

def _texts_to_normalized(results: List[Tuple[str, str]]) -> List[Tuple[str, str, bytes]]:
    """
    (basename_no_ext, text) → (basename_no_ext, '.txt', utf8_bytes) with size filter.
    """
    out: List[Tuple[str, str, bytes]] = []
    for base_no_ext, text in results:
        b = text.encode("utf-8")
        if len(b) >= MIN_TEXT_BYTES:
            out.append((base_no_ext, ".txt", b))
    return out

def write_clean_outputs_for_archive(src_archive: Path, results: List[Tuple[str, str, bytes]], cleaned_root: Path, rel_parent: Path, verbose: bool):
    """
    Archive case:
    - >1 valid leaves: create folder <archive_basename>/ and write all leaf files inside it
    - =1 valid leaf: write that single file directly in rel_parent (replacing the archive path)
    """
    if not results:
        return

    if len(results) == 1:
        base_no_ext, out_ext, content = results[0]
        out_path = cleaned_root / rel_parent / f"{base_no_ext}{out_ext}"
        final_path = _write_bytes_unique(out_path, content)
        if verbose:
            print(f"      wrote {final_path}")
        return

    archive_dir = cleaned_root / rel_parent / src_archive.stem
    archive_dir.mkdir(parents=True, exist_ok=True)
    for base_no_ext, out_ext, content in results:
        out_path = archive_dir / f"{base_no_ext}{out_ext}"
        final_path = _write_bytes_unique(out_path, content)
        if verbose:
            print(f"      wrote {final_path}")

def write_clean_output_for_leaf(src_file: Path, results: List[Tuple[str, str, bytes]], cleaned_root: Path, rel_parent: Path, verbose: bool):
    """
    Non-archive leaf case:
    - Typically 1 output; if >1 (edge case), write all.
    """
    if not results:
        return
    for base_no_ext, out_ext, content in results:
        out_path = cleaned_root / rel_parent / f"{base_no_ext}{out_ext}"
        final_path = _write_bytes_unique(out_path, content)
        if verbose:
            print(f"      wrote {final_path}")

# ── Main traversal ────────────────────────────────────────────────────────────

def process_tree(src_root: Path, dst_root: Path, recursive: bool = False, verbose: bool = False):
    """
    Walk src_root, write cleaned outputs to dst_root following the rules.
    """
    if not src_root.exists() or not src_root.is_dir():
        raise NotADirectoryError(src_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    candidates = [p for p in (src_root.rglob("*") if recursive else src_root.iterdir()) if p.is_file()]
    total = len(candidates)
    kept_files = 0
    kept_leaves = 0

    if verbose:
        print(f"[INFO] Scanning {total} file(s) from {src_root} → {dst_root}")

    for idx, src_path in enumerate(sorted(candidates), 1):
        rel_parent = src_path.relative_to(src_root).parent
        ext = src_path.suffix.lower()

        if verbose:
            print(f"[{idx}/{total}] {src_path}")

        try:
            items = extract_items_from_path(src_path, trim=False, normalize=True)  # [(base, text)]

        except Exception as e:
            print(f"[ERROR] Failed to scan {src_path}: {e}", file=sys.stderr)
            continue

        # Normalize to .txt bytes and apply size filter
        norm = _texts_to_normalized(items)

        if not norm:
            if verbose:
                print("      kept 0 (no valid leaves or below size threshold)")
            continue

        try:
            if ext in ARCHIVE_EXTS:
                write_clean_outputs_for_archive(src_path, norm, dst_root, rel_parent, verbose)
            elif ext in PROCESSABLE_EXTS:
                write_clean_output_for_leaf(src_path, norm, dst_root, rel_parent, verbose)
            else:
                # Shouldn't happen due to extract_items_from_path raising for unsupported
                continue
        except Exception as e:
            print(f"[ERROR] Failed to write outputs for {src_path}: {e}", file=sys.stderr)
            continue

        if verbose:
            print(f"      kept {len(norm)}")
        kept_files += 1
        kept_leaves += len(norm)

    print(f"[✓] Cleaned corpus written to: {dst_root}  "
          f"(items kept: {kept_files}/{total}, leaves written: {kept_leaves})")

# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Prepare a cleaned corpus directory from a source tree.")
    ap.add_argument("src_dir", help="Source directory to scan")
    ap.add_argument("dst_dir", help="Destination cleaned directory")
    ap.add_argument("--recursive", action="store_true", help="Recurse into subdirectories")
    ap.add_argument("-v", "--verbose", action="store_true", help="Print per-file progress")
    args = ap.parse_args()

    src_root = Path(args.src_dir).resolve()
    dst_root = Path(args.dst_dir).resolve()

    process_tree(src_root, dst_root, recursive=args.recursive, verbose=args.verbose)

if __name__ == "__main__":
    main()
