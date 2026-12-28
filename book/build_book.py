"""Build or extend the professional game index (SQLite) from SGF collections.

Usage:
  py book/build_book.py book/raw/pro2000+.txt
  py book/build_book.py book/raw/foxwq9d.tar.bz2 --append --since 2013 --until 2020

Output: book/pro_games.db — position hash -> pro continuation stats (x, y, games, black wins*2)
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import struct
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "book" / "pro_games.db"
MOVE_RE = re.compile(r";([BW])\[([a-s][a-s])\]")
LETTERS = "abcdefghijklmnopqrstuvwxyz"
PACK = struct.Struct("<BBHH")
BATCH_GAMES = 2500


def key_of(grid: np.ndarray, color: int) -> bytes:
    return hashlib.blake2b(bytes((color,)) + grid.tobytes(), digest_size=8).digest()


def iter_sgf_blocks(path: Path):
    if path.name.endswith((".tar.bz2", ".tar.gz", ".tar")):
        with tarfile.open(path, "r:*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                yield f.read().decode("utf-8", errors="replace")
    elif path.suffix == ".zip":
        import zipfile
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                text = z.read(name).decode("utf-8", errors="replace")
                if text.startswith("(;GM[1]"):
                    yield from (s for s in text.split("(;GM[1]") if s)
                else:
                    yield text
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
        yield from (s for s in text.split("(;GM[1]") if s)


def pack_candidates(cands: dict[tuple[int, int], list[int]]) -> bytes:
    items = sorted(cands.items(), key=lambda kv: kv[1][0], reverse=True)[:8]
    return b"".join(PACK.pack(x, y, min(65535, v[0]), min(65535, v[1])) for (x, y), v in items)


def flush(con, acc):
    cur = con.cursor()
    for k in sorted(acc):
        cands = acc[k]
        old = cur.execute("SELECT c FROM pos WHERE k=?", (k,)).fetchone()
        if old:
            for off in range(0, len(old[0]), PACK.size):
                x, y, cnt, bw = PACK.unpack_from(old[0], off)
                slot = cands[(x, y)]
                slot[0] += cnt
                slot[1] += bw
        cur.execute("INSERT OR REPLACE INTO pos VALUES(?,?)", (k, pack_candidates(cands)))
    acc.clear()
    con.commit()


def main():
    argv = sys.argv[1:]
    append = "--append" in argv
    since = 0
    until = 0
    max_games = 0
    if "--since" in argv:
        since = int(argv[argv.index("--since") + 1])
    if "--until" in argv:
        until = int(argv[argv.index("--until") + 1])
    if "--max-games" in argv:
        max_games = int(argv[argv.index("--max-games") + 1])
    positional = [a for a in argv if not a.startswith("--") and (not a.lstrip("-").isdigit() or a.endswith((".txt", ".bz2", ".gz", ".zip")))]
    src = Path(positional[0]) if positional else ROOT / "book" / "raw" / "pro2000+.txt"
    OUT.parent.mkdir(exist_ok=True)
    if not append:
        OUT.unlink(missing_ok=True)
    con = sqlite3.connect(str(OUT))
    # Keep rollback journal enabled: killing the process mid-flush must not corrupt the DB.
    con.execute("PRAGMA journal_mode=DELETE")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("CREATE TABLE IF NOT EXISTS pos (k BLOB PRIMARY KEY, c BLOB) WITHOUT ROWID")
    con.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
    prev_games = 0
    if append:
        row = con.execute("SELECT v FROM meta WHERE k='games'").fetchone()
        prev_games = int(row[0]) if row else 0

    acc: dict[bytes, dict[tuple[int, int], list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    games = positions = skipped = 0
    for text in iter_sgf_blocks(src):
        if not text.startswith("(;GM[1]"):
            text = "(;GM[1]" + text.lstrip(";")
        sz = re.search(r"SZ\[(\d+)\]", text)
        if sz and int(sz.group(1)) != 19:
            skipped += 1
            continue
        ha = re.search(r"HA\[(\d+)\]", text)
        if ha and int(ha.group(1)) > 0:  # handicap games distort opening positions
            skipped += 1
            continue
        if since or until:
            date_m = re.search(r"(?:DT|GN)\[(\d{4})", text)
            if not date_m:
                if since:
                    skipped += 1
                    continue
            else:
                year = int(date_m.group(1))
                if (since and year < since) or (until and year > until):
                    skipped += 1
                    continue
        re_m = re.search(r"RE\[([^]]+)\]", text)
        res = re_m.group(1) if re_m else ""
        black_win2 = 2 if res.startswith("B+") else (0 if res.startswith("W+") else 1)
        moves = [(1 if c == "B" else 2, LETTERS.index(v[0]), LETTERS.index(v[1]))
                 for c, v in MOVE_RE.findall(text)]
        if len(moves) < 10:
            skipped += 1
            continue
        grid = np.zeros((19, 19), dtype=np.int8)
        for color, x, y in moves:
            if not (0 <= x < 19 and 0 <= y < 19):
                break
            stats = acc[key_of(grid, color)][(x, y)]
            stats[0] += 1
            stats[1] += black_win2
            grid[y, x] = color
            positions += 1
        games += 1
        if games % (BATCH_GAMES * 4) == 0:
            flush(con, acc)
            print(f"  processed {games} games, {positions} plies (skipped {skipped})", flush=True)
            # Create book/.stop_build to finish cleanly after the current batch.
            if (OUT.parent / ".stop_build").exists():
                (OUT.parent / ".stop_build").unlink(missing_ok=True)
                print("  stop flag detected, finishing cleanly", flush=True)
                break
        if max_games and games >= max_games:
            break
    flush(con, acc)
    n = con.execute("SELECT COUNT(*) FROM pos").fetchone()[0]
    con.execute("INSERT OR REPLACE INTO meta VALUES ('games', ?)", (str(prev_games + games),))
    con.execute("INSERT OR REPLACE INTO meta VALUES ('positions', ?)", (str(n),))
    con.commit()
    con.close()
    print(f"done: {OUT} +{games} games, {positions} plies, {n} unique positions, {OUT.stat().st_size/1048576:.1f} MB")


if __name__ == "__main__":
    main()
