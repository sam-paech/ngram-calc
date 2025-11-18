#!/usr/bin/env python3
# merge_shards.py
# Merge per-worker shard DBs (e.g., ngrams_w0.sqlite, ngrams_w1.sqlite, …)
# into a FINAL DB (new or existing). Idempotency is by (shard_path, size_bytes).

import argparse
import glob
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import List, Tuple

DEFAULT_FINAL_DB   = os.getenv("FINAL_DB_PATH", "ngrams_final.sqlite")
DEFAULT_SHARD_GLOB = os.getenv("SHARD_GLOB", "ngrams_w*.sqlite")
DEFAULT_PAGE_SIZE  = int(os.getenv("FINAL_PAGE_SIZE", "65536"))
DEFAULT_CACHE_MB   = int(os.getenv("FINAL_CACHE_MB", "1024"))

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge sharded n-gram SQLite DBs into a final DB.")
    p.add_argument("--out", dest="out_db", default=DEFAULT_FINAL_DB,
                   help=f"Path to final DB (default: {DEFAULT_FINAL_DB})")
    p.add_argument("--shard-glob", dest="shard_glob", default=DEFAULT_SHARD_GLOB,
                   help=f"Glob for shard DBs (default: {DEFAULT_SHARD_GLOB})")
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite the output DB if it already exists (rebuild fresh).")
    p.add_argument("--delete-shards", action="store_true",
                   help="Delete shard files after successful merge.")
    p.add_argument("--analyze", action="store_true",
                   help="Run ANALYZE on the final DB after merge.")
    p.add_argument("--no-idempotent", action="store_true",
                   help="Merge everything even if (path,size) already recorded (can double-count).")
    return p.parse_args()

def list_shards(pattern: str) -> List[Path]:
    return [Path(p) for p in sorted(glob.glob(pattern))]

def connect_final(db_path: Path, overwrite: bool, cache_mb: int) -> Tuple[sqlite3.Connection, bool]:
    if db_path.exists() and overwrite:
        db_path.unlink()
    is_new = not db_path.exists()
    conn = sqlite3.connect(str(db_path))
    if is_new:
        conn.execute(f"PRAGMA page_size={DEFAULT_PAGE_SIZE};")
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA wal_autocheckpoint=100000;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    if cache_mb > 0:
        conn.execute(f"PRAGMA cache_size={-cache_mb * 1024};")
    return conn, is_new

def ensure_final_schema(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS bigrams (
            ngram TEXT PRIMARY KEY,
            cnt   INTEGER NOT NULL
        ) WITHOUT ROWID;
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trigrams (
            ngram TEXT PRIMARY KEY,
            cnt   INTEGER NOT NULL
        ) WITHOUT ROWID;
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS merge_log (
            shard_path TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            merged_at  INTEGER NOT NULL,
            PRIMARY KEY (shard_path, size_bytes)
        ) WITHOUT ROWID;
    """)

def attach(conn: sqlite3.Connection, path: Path, alias: str) -> None:
    conn.execute(f"ATTACH DATABASE ? AS {alias}", (str(path),))

def detach(conn: sqlite3.Connection, alias: str) -> None:
    conn.execute(f"DETACH DATABASE {alias}")

def shard_size(path: Path) -> int:
    return int(path.stat().st_size)

def already_merged_by_size(conn: sqlite3.Connection, path: Path, size_bytes: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM merge_log WHERE shard_path=? AND size_bytes=?",
        (str(path), size_bytes)
    ).fetchone()
    return bool(row)

def record_merged(conn: sqlite3.Connection, path: Path, size_bytes: int) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO merge_log(shard_path, size_bytes, merged_at) "
        "VALUES(?, ?, CAST(strftime('%s','now') AS INTEGER))",
        (str(path), size_bytes)
    )

def merge_table_add(conn: sqlite3.Connection, alias: str, table: str) -> None:
    # Portable additive merge without UPSERT:
    conn.execute(f"""
        INSERT OR REPLACE INTO main.{table}(ngram, cnt)
        SELECT s.ngram,
               COALESCE((SELECT m.cnt FROM main.{table} AS m WHERE m.ngram = s.ngram), 0) + s.cnt
        FROM {alias}.{table} AS s;
    """)

def merge_one_shard(conn: sqlite3.Connection, shard: Path, alias: str, idempotent: bool) -> bool:
    size_bytes = shard_size(shard)
    if idempotent and already_merged_by_size(conn, shard, size_bytes):
        print(f"[SKIP] {shard.name} (path,size already merged: {size_bytes} bytes)")
        return False
    attach(conn, shard, alias)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            merge_table_add(conn, alias, "bigrams")
            merge_table_add(conn, alias, "trigrams")
            record_merged(conn, shard, size_bytes)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        detach(conn, alias)
    return True

def main() -> None:
    args = parse_args()
    out_path = Path(args.out_db)
    shards = list_shards(args.shard_glob)
    if not shards:
        print(f"[INFO] No shard DBs matched: {args.shard_glob}")
        sys.exit(0)

    conn, is_new = connect_final(out_path, overwrite=args.overwrite, cache_mb=DEFAULT_CACHE_MB)
    try:
        ensure_final_schema(conn)
        print(f"[INFO] Merging {len(shards)} shard(s) → {out_path} ({'new' if is_new else 'existing'})")

        merged = 0
        for i, shard in enumerate(shards):
            alias = f"s{i}"
            t0 = time.time()
            print(f"[INFO]  [{i+1}/{len(shards)}] {shard.name} …", flush=True)
            if merge_one_shard(conn, shard, alias, idempotent=not args.no_idempotent):
                merged += 1
            dt = time.time() - t0
            print(f"[INFO]  [{i+1}/{len(shards)}] {shard.name} … done in {dt:.1f}s", flush=True)

        if args.analyze:
            print("[INFO] ANALYZE …")
            conn.execute("ANALYZE;")

        print(f"[INFO] Merge complete. Shards merged this run: {merged}/{len(shards)}")
    finally:
        conn.close()

    if args.delete_shards:
        deleted = 0
        for shard in shards:
            try:
                shard.unlink()
                deleted += 1
            except Exception as e:
                print(f"[WARN] Could not delete {shard}: {e}", file=sys.stderr)
        print(f"[INFO] Deleted {deleted}/{len(shards)} shard files.")

if __name__ == "__main__":
    main()
