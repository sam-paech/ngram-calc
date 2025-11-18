# main.py
# Sharded ingest: each worker writes to its own SQLite shard DB.
# A central "meta" DB holds deterministic file→worker assignments and processed state.
# Now supports directory scanning, multi-format extraction, de-dup, and failure-marking.

import glob
import os
import sys
import time
import signal
import sqlite3
from collections import Counter
from multiprocessing import Process, Queue
from pathlib import Path
from typing import Dict, Tuple, Iterator, List, Optional

from tqdm import tqdm

# Project-local
from process_text import process_path  # unified entrypoint

# ───────────────────────────────────────────────────────────────────────────────
# Config
# ───────────────────────────────────────────────────────────────────────────────
META_DB_PATH   = Path(os.getenv("META_DB_PATH", "ngrams.sqlite"))  # assignments & progress live here
SHARD_BASENAME = os.getenv("SHARD_BASENAME", "ngrams_w")           # shard file names = f"{SHARD_BASENAME}{i}.sqlite"

# Directory to scan (non-recursive)
INPUT_DIR      = Path(os.getenv("INPUT_DIR", "/mnt/i/ebooks"))
SUPPORTED_EXTS = {".txt", ".zip", ".rar", ".7z", ".mobi", ".epub", ".rtf"}

MAX_WORKERS     = int(os.getenv("MAX_WORKERS", "4"))      # one DB per worker
BATCH_SIZE      = int(os.getenv("BATCH_SIZE", "10000"))   # chunk executemany inserts
FLUSH_EVERY_N   = int(os.getenv("FLUSH_EVERY_N", "200"))  # files per write
BUSY_TIMEOUT_MS = int(os.getenv("BUSY_TIMEOUT_MS", "300000"))
MAX_DB_RETRIES  = int(os.getenv("MAX_DB_RETRIES", "20"))
BACKOFF_START   = float(os.getenv("BACKOFF_START", "0.25"))
BACKOFF_CAP     = float(os.getenv("BACKOFF_CAP", "3.0"))
SAVE_PROCESSED = os.getenv("SAVE_PROCESSED", "1") == "1"
# Optional trimming controls
TRIM = os.getenv("TRIM", "0") == "1"                      # "1" enable midpoint trimming, "0" disable
_TRIM_FRAC = os.getenv("TRIM_FRAC", "").strip()           # e.g., "0" to disable fallback end-trim
TRIM_FRAC_VAL = float(_TRIM_FRAC) if _TRIM_FRAC != "" else None
NORMALIZE_QUOTES = os.getenv("NORMALIZE_QUOTES", "1") == "1"

# ───────────────────────────────────────────────────────────────────────────────
# SQLite helpers
# ───────────────────────────────────────────────────────────────────────────────

def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS};")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA wal_autocheckpoint=100000;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    return conn

def _with_db_write(db_path: Path, apply) -> None:
    attempt = 0
    delay = BACKOFF_START
    while True:
        attempt += 1
        conn = None
        try:
            conn = _connect(db_path)
            conn.execute("BEGIN IMMEDIATE;")
            apply(conn)
            conn.commit()
            return
        except sqlite3.OperationalError as e:
            msg = str(e).lower()
            locked = ("database is locked" in msg) or ("database is busy" in msg) or ("database schema is locked" in msg)
            if locked and attempt <= MAX_DB_RETRIES:
                try:
                    if conn: conn.rollback()
                except Exception:
                    pass
                time.sleep(delay)
                delay = min(delay * 1.5, BACKOFF_CAP)
                continue
            raise
        finally:
            if conn:
                conn.close()

# ───────────────────────────────────────────────────────────────────────────────
# Meta DB (assignments, progress, de-dup)
# ───────────────────────────────────────────────────────────────────────────────

def init_meta_db(meta_db: Path) -> None:
    def _apply(c: sqlite3.Connection):
        c.execute("""
            CREATE TABLE IF NOT EXISTS meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            ) WITHOUT ROWID;
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS assignments (
                path      TEXT PRIMARY KEY,
                worker    INTEGER NOT NULL,
                processed INTEGER NOT NULL DEFAULT 0,
                chars     INTEGER NOT NULL DEFAULT 0,
                words     INTEGER NOT NULL DEFAULT 0
            ) WITHOUT ROWID;
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_assign_worker ON assignments(worker);")
        # NEW: global de-dup on extracted text basename (no extension)
        c.execute("""
            CREATE TABLE IF NOT EXISTS dedupe (
                basename TEXT PRIMARY KEY
            ) WITHOUT ROWID;
        """)
    _with_db_write(meta_db, _apply)

def get_meta(meta_db: Path, key: str) -> Optional[str]:
    conn = _connect(meta_db)
    try:
        row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None
    finally:
        conn.close()

def set_meta(meta_db: Path, key: str, value: str) -> None:
    def _apply(c: sqlite3.Connection):
        c.execute("INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
    _with_db_write(meta_db, _apply)

def count_assignments(meta_db: Path) -> int:
    conn = _connect(meta_db)
    try:
        (n,) = conn.execute("SELECT COUNT(*) FROM assignments").fetchone()
        return int(n or 0)
    finally:
        conn.close()

def upsert_assignments(meta_db: Path, paths: List[str], workers: List[int]) -> None:
    assert len(paths) == len(workers)
    rows = list(zip(paths, workers))
    def _apply(c: sqlite3.Connection):
        c.executemany(
            "INSERT INTO assignments(path, worker, processed) VALUES(?, ?, 0) "
            "ON CONFLICT(path) DO NOTHING",
            rows
        )
    _with_db_write(meta_db, _apply)

def unprocessed_for_worker(meta_db: Path, worker: int) -> List[str]:
    conn = _connect(meta_db)
    try:
        rows = conn.execute(
            "SELECT path FROM assignments WHERE worker=? AND processed=0 ORDER BY path", (worker,)
        ).fetchall()
        return [r[0] for r in rows]
    finally:
        conn.close()

def mark_processed(meta_db: Path, results: List[Tuple[str, int, int]]) -> None:
    if not results:
        return
    def _apply(c: sqlite3.Connection):
        c.executemany(
            "UPDATE assignments SET processed=1, chars=?, words=? WHERE path=?",
            [(ch, wd, p) for (p, ch, wd) in results]
        )
    _with_db_write(meta_db, _apply)

def totals(meta_db: Path) -> Tuple[int, int, int]:
    conn = _connect(meta_db)
    try:
        row = conn.execute(
            "SELECT COALESCE(SUM(chars),0), COALESCE(SUM(words),0), SUM(CASE WHEN processed=1 THEN 1 ELSE 0 END) "
            "FROM assignments"
        ).fetchone()
        return int(row[0]), int(row[1]), int(row[2])
    finally:
        conn.close()

def all_paths_in_assignments() -> List[str]:
    conn = _connect(META_DB_PATH)
    try:
        rows = conn.execute("SELECT path FROM assignments").fetchall()
        return [r[0] for r in rows]
    finally:
        conn.close()

# De-dup claim
def dedupe_claim(basename_no_ext: str) -> bool:
    inserted = [False]
    def _apply(c: sqlite3.Connection):
        try:
            c.execute("INSERT INTO dedupe(basename) VALUES (?)", (basename_no_ext,))
            inserted[0] = True
        except sqlite3.IntegrityError:
            inserted[0] = False
    _with_db_write(META_DB_PATH, _apply)
    return inserted[0]

# ───────────────────────────────────────────────────────────────────────────────
# Shard DB (one per worker)
# ───────────────────────────────────────────────────────────────────────────────

def shard_db_path(worker: int) -> Path:
    return Path(f"{SHARD_BASENAME}{worker}.sqlite")

def init_shard_db(path: Path) -> None:
    def _apply(c: sqlite3.Connection):
        c.execute("""
            CREATE TABLE IF NOT EXISTS bigrams (
                ngram TEXT PRIMARY KEY,
                cnt   INTEGER NOT NULL
            ) WITHOUT ROWID;
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS trigrams (
                ngram TEXT PRIMARY KEY,
                cnt   INTEGER NOT NULL
            ) WITHOUT ROWID;
        """)
    _with_db_write(path, _apply)

def upsert_from_temp(conn: sqlite3.Connection, final_table: str, items: List[Tuple[str, int]]) -> None:
    if not items:
        return
    conn.execute("DROP TABLE IF EXISTS tmp_ingest;")
    conn.execute("CREATE TEMP TABLE tmp_ingest(ngram TEXT, cnt INTEGER);")
    items.sort(key=lambda x: x[0])
    if len(items) > BATCH_SIZE:
        for i in range(0, len(items), BATCH_SIZE):
            conn.executemany("INSERT INTO tmp_ingest(ngram, cnt) VALUES (?, ?)", items[i:i+BATCH_SIZE])
    else:
        conn.executemany("INSERT INTO tmp_ingest(ngram, cnt) VALUES (?, ?)", items)
    conn.execute(f"""
        INSERT INTO {final_table}(ngram, cnt)
        SELECT ngram, SUM(cnt) AS s
        FROM tmp_ingest
        GROUP BY ngram
        ON CONFLICT(ngram) DO UPDATE SET cnt = cnt + excluded.cnt;
    """)
    conn.execute("DROP TABLE IF EXISTS tmp_ingest;")

# ───────────────────────────────────────────────────────────────────────────────
# Worker
# ───────────────────────────────────────────────────────────────────────────────

def worker_process(
    worker_id: int,
    files: List[str],
    progress: "Queue",
    *,
    save_enabled: bool = False,
    input_root: Optional[Path] = None,
    output_root: Optional[Path] = None,
    trim: bool = True,
    trim_frac: Optional[float] = None,
    normalize: bool = True,
) -> None:


    """
    Processes assigned files sequentially, writing to its dedicated shard DB.
    We retain the original tokenization/stopword/ngram behavior via process_path.
    On failure, mark the file processed with (0,0) so it isn't retried.
    """
    shard_path = shard_db_path(worker_id)
    init_shard_db(shard_path)
    shard_conn = _connect(shard_path)

    def claim_basename(basename_no_ext: str) -> bool:
        return dedupe_claim(basename_no_ext)

    try:
        def file_batch_iter() -> Iterator[List[str]]:
            batch: List[str] = []
            for p in files:
                batch.append(p)
                if len(batch) == FLUSH_EVERY_N:
                    yield batch
                    batch = []
            if batch:
                yield batch

        for batch in file_batch_iter():
            bigram_counts = Counter()
            trigram_counts = Counter()
            results: List[Tuple[str, int, int]] = []

            for pth in batch:
                try:
                    chars, words, bigrams, trigrams = process_path(
                        pth,
                        claim_basename,
                        save_enabled=save_enabled,
                        input_root=input_root,
                        output_root=output_root,
                        trim=trim,
                        trim_frac=trim_frac,
                        normalize=normalize,
                    )


                    bigram_counts.update(bigrams)
                    trigram_counts.update(trigrams)
                    results.append((pth, chars, words))
                except KeyboardInterrupt:
                    raise
                except Exception:
                    results.append((pth, 0, 0))  # mark failure as processed

            shard_conn.execute("BEGIN IMMEDIATE;")
            upsert_from_temp(shard_conn, "bigrams", list(bigram_counts.items()))
            upsert_from_temp(shard_conn, "trigrams", list(trigram_counts.items()))
            shard_conn.commit()

            progress.put(("BATCH_RESULT", worker_id, results))
            progress.put(("PROCESSED", len(batch)))

        progress.put(("DONE", worker_id))
    except KeyboardInterrupt:
        try:
            shard_conn.rollback()
        except Exception:
            pass
        progress.put(("DONE", worker_id))
    finally:
        shard_conn.close()

# ───────────────────────────────────────────────────────────────────────────────
# Main
# ───────────────────────────────────────────────────────────────────────────────

def discover_input_files(spec: Path | str, *, debug: bool = True) -> List[str]:
    """
    Discover candidate input files.

    Accepts either:
      - a directory path (recursive scan)
      - or a glob pattern string (supports ** for recursion)

    Returns absolute paths as strings.
    """
    supported = {ext.casefold() for ext in SUPPORTED_EXTS}
    found: List[str] = []
    skipped_counts = {
        "not_found": 0,
        "dir_only": 0,
        "unsupported_ext": 0,
        "other": 0,
    }
    sample_skips: List[tuple[str, str]] = []  # up to a handful of examples

    def maybe_note_skip(p: Path, reason: str) -> None:
        skipped_counts[reason] = skipped_counts.get(reason, 0) + 1
        if len(sample_skips) < 10:
            try:
                sample_skips.append((str(p), reason))
            except Exception:
                pass

    # Resolve input “spec”
    if isinstance(spec, Path):
        target = spec
        if not target.exists():
            if debug:
                print(f"[discover] Path does not exist: {target}")
            return []
        # Recursive scan
        for p in target.rglob("*"):
            try:
                if not p.is_file():
                    maybe_note_skip(p, "dir_only")
                    continue
                ext = p.suffix.casefold()
                if ext in supported:
                    found.append(str(p.resolve()))
                else:
                    maybe_note_skip(p, "unsupported_ext")
            except Exception:
                maybe_note_skip(p, "other")
    else:
        # Treat as a glob pattern
        pattern = spec
        matched_any = False
        for s in glob.iglob(pattern, recursive=True):
            matched_any = True
            p = Path(s)
            try:
                if not p.exists():
                    maybe_note_skip(p, "not_found")
                    continue
                if not p.is_file():
                    maybe_note_skip(p, "dir_only")
                    continue
                ext = p.suffix.casefold()
                if ext in supported:
                    found.append(str(p.resolve()))
                else:
                    maybe_note_skip(p, "unsupported_ext")
            except Exception:
                maybe_note_skip(p, "other")
        if not matched_any and debug:
            print(f"[discover] Glob matched nothing: {pattern}")

    found.sort()

    if debug:
        total_skipped = sum(skipped_counts.values())
        print(
            "[discover] "
            f"found={len(found)} skipped={total_skipped} "
            f"(unsupported_ext={skipped_counts['unsupported_ext']}, "
            f"dir_only={skipped_counts['dir_only']}, not_found={skipped_counts['not_found']}, "
            f"other={skipped_counts['other']})"
        )
        if not found and sample_skips:
            print("[discover] sample skips:")
            for path, reason in sample_skips:
                print(f"  - {reason}: {path}")

    return found


def main():
    # 1) Init meta DB
    init_meta_db(META_DB_PATH)

    # 2) Gather all candidate files from INPUT_DIR
    # Allow INPUT_DIR to be either a directory (recursive) or a glob pattern.
    input_spec = INPUT_DIR if INPUT_DIR.exists() else os.getenv("INPUT_DIR", str(INPUT_DIR))
    all_inputs = discover_input_files(input_spec, debug=True)

    if not all_inputs:
        print(f"No input files found in {INPUT_DIR} with supported extensions {sorted(SUPPORTED_EXTS)}.")
        return
    
    # Optional processed text output
    
    INPUT_ROOT_RESOLVED: Optional[Path] = None
    OUTPUT_ROOT_RESOLVED: Optional[Path] = None
    if SAVE_PROCESSED:
        if INPUT_DIR.exists() and INPUT_DIR.is_dir():
            INPUT_ROOT_RESOLVED = INPUT_DIR.resolve()
            OUTPUT_ROOT_RESOLVED = Path(str(INPUT_DIR) + "_PROCESSED").resolve()
            OUTPUT_ROOT_RESOLVED.mkdir(parents=True, exist_ok=True)
            print(f"[processed-output] root={OUTPUT_ROOT_RESOLVED}")
        else:
            print("[FATAL] SAVE_PROCESSED=1 requires INPUT_DIR to be a concrete directory, not a glob.")
            sys.exit(1)


    # 3) Validate or create deterministic assignments
    existing = count_assignments(META_DB_PATH)
    recorded_workers = get_meta(META_DB_PATH, "num_workers")
    if existing == 0:
        workers = [(i % MAX_WORKERS) for i in range(len(all_inputs))]
        upsert_assignments(META_DB_PATH, all_inputs, workers)
        set_meta(META_DB_PATH, "num_workers", str(MAX_WORKERS))
    else:
        if recorded_workers is None:
            set_meta(META_DB_PATH, "num_workers", str(MAX_WORKERS))
        elif int(recorded_workers) != MAX_WORKERS:
            print(f"[FATAL] Existing assignments were created with num_workers={recorded_workers}, "
                  f"but this run has MAX_WORKERS={MAX_WORKERS}.")
            print("        To change worker count, finish/merge or clear assignments first.")
            sys.exit(1)

        # Add newly discovered files (e.g., new directory contents) without disturbing existing rows
        existing_paths = set(all_paths_in_assignments())
        new_paths = [p for p in all_inputs if p not in existing_paths]
        if new_paths:
            offs = existing
            workers = [((offs + i) % MAX_WORKERS) for i in range(len(new_paths))]
            upsert_assignments(META_DB_PATH, new_paths, workers)

    # 4) Unprocessed work per worker
    per_worker_files: Dict[int, List[str]] = {i: unprocessed_for_worker(META_DB_PATH, i) for i in range(MAX_WORKERS)}
    total_files = sum(len(v) for v in per_worker_files.values())
    print(f"{total_files} files to process (MAX_WORKERS={MAX_WORKERS}, BATCH_SIZE={BATCH_SIZE}, FLUSH_EVERY_N={FLUSH_EVERY_N})")

    if total_files == 0:
        ctot, wtot, done_count = totals(META_DB_PATH)
        print(f"Nothing to do. Done={done_count} files, {ctot:,} chars, {wtot:,} words.")
        return

    # 5) Spawn workers
    progress: Queue = Queue(maxsize=MAX_WORKERS * 8)
    procs: List[Process] = []
    for wid in range(MAX_WORKERS):
        files = per_worker_files[wid]
        if not files:
            continue
        p = Process(
            target=worker_process,
            args=(wid, files, progress),
            kwargs=dict(
                save_enabled=SAVE_PROCESSED,
                input_root=INPUT_ROOT_RESOLVED,
                output_root=OUTPUT_ROOT_RESOLVED,
                trim=TRIM,
                trim_frac=TRIM_FRAC_VAL,
                normalize=NORMALIZE_QUOTES,
            ),
            daemon=True,
        )


        p.start()
        procs.append(p)

    # 6) Progress loop
    done_workers = 0
    try:
        with tqdm(total=total_files, unit="file") as pbar:
            last_postfix_update = 0
            while done_workers < len(procs):
                try:
                    evt = progress.get(timeout=0.5)
                except Exception:
                    evt = None

                if evt:
                    tag = evt[0]
                    if tag == "PROCESSED":
                        pbar.update(evt[1])
                    elif tag == "BATCH_RESULT":
                        _, wid, results = evt
                        try:
                            mark_processed(META_DB_PATH, results)
                        except Exception as e:
                            print(f"[WARN] Failed to mark processed for worker {wid}: {e}")
                    elif tag == "DONE":
                        done_workers += 1

                if pbar.n - last_postfix_update >= 50 or pbar.n == total_files:
                    ctot, wtot, done_count = totals(META_DB_PATH)
                    pbar.set_postfix({"chars": f"{ctot:,}", "words": f"{wtot:,}", "done": done_count})
                    last_postfix_update = pbar.n

    except KeyboardInterrupt:
        print("\n[!] Ctrl-C detected — terminating workers…")
        for p in procs:
            try:
                if p.is_alive():
                    p.terminate()
            except Exception:
                pass
        for p in procs:
            try:
                p.join(timeout=2.0)
            except Exception:
                pass
        ctot, wtot, done_count = totals(META_DB_PATH)
        print(f"[!] Progress saved so far: {done_count} files, {ctot:,} chars, {wtot:,} words")
        sys.exit(130)
    finally:
        for p in procs:
            try:
                p.join()
            except Exception:
                pass

    ctot, wtot, done_count = totals(META_DB_PATH)
    print(f"[✓] Completed: {done_count} files, {ctot:,} chars, {wtot:,} words")
    print("You can now run merge_shards.py to consolidate shard DBs into the final tables.")

if __name__ == "__main__":
    main()
