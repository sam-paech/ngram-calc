import sqlite3
from pathlib import Path
from typing import List, Tuple

def init_db(db_path: Path):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS bigrams (
            ngram TEXT PRIMARY KEY,
            cnt INTEGER NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trigrams (
            ngram TEXT PRIMARY KEY,
            cnt INTEGER NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS files (
            path TEXT PRIMARY KEY,
            chars INTEGER,
            words INTEGER,
            processed INTEGER NOT NULL
        )
    """)
    conn.commit()
    return conn

def mark_file_processed(conn: sqlite3.Connection, path: str, chars: int, words: int):
    conn.execute(
        "INSERT OR REPLACE INTO files(path, chars, words, processed) VALUES(?, ?, ?, 1)",
        (path, chars, words)
    )

def batch_upsert(conn: sqlite3.Connection, table: str, items: List[Tuple[str, int]], batch_size: int = 500):
    """items = [(ngram, count), ...]"""
    sql = f"""
        INSERT INTO {table}(ngram, cnt)
        VALUES(?, ?)
        ON CONFLICT(ngram) DO UPDATE SET cnt = cnt + excluded.cnt
    """
    for i in range(0, len(items), batch_size):
        conn.executemany(sql, items[i:i+batch_size])
