"""Persistent KataGo GTP/analysis service with automatic restart.

Drop `katago.exe`, a `*.bin.gz` network and optionally `gtp.cfg` into the
`katago/` folder next to main.py to enable pro-level analysis. If KataGo is
absent, the app uses the built-in offline heuristic engine.
"""

from __future__ import annotations

import json
import queue
import re
import socket
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from .ai import MoveSuggestion
from .board import BLACK, WHITE, Board, coord_to_sgf, sgf_to_coord

ROOT = Path(__file__).resolve().parent.parent


class KataGoEngine:
    """KataGo GTP engine, running either as a local subprocess or over TCP.

    Remote mode: if `katago/remote.json` exists with {"host": ..., "port": ...},
    the engine connects to a TCP bridge (see katago/katago_server.py) instead of
    spawning a local process — for running KataGo on a cloud GPU notebook.
    """

    def __init__(self, folder: Path | None = None):
        self.folder = folder or (ROOT / "katago")
        self.proc: subprocess.Popen | None = None
        self._sock: socket.socket | None = None
        self._lines: queue.Queue[str] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._lock = threading.RLock()
        self._position_key: tuple | None = None
        self._pos_grid: np.ndarray | None = None  # last synced position for incremental play
        self._pondering = False
        self._board_size = 19
        self._to_move_color = BLACK
        self._winrate_black = True
        self.version = ""
        self.model = ""
        self.restart_count = 0
        self.remote_cfg = self._find_remote()
        self._max_visits: int | None = None  # lazy-parsed from gtp.cfg
        self.available = self.remote_cfg is not None or self._find_files() is not None

    def _cfg_value(self, key: str, default: str | None = None) -> str | None:
        """Read a top-level KEY = VALUE setting from gtp.cfg."""
        try:
            cfg_path = Path(getattr(self, "folder", ROOT)) / "gtp.cfg"
            for line in cfg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.split("#")[0].strip()
                if "=" in s and s.split("=", 1)[0].strip().lower() == key.lower():
                    return s.split("=", 1)[1].strip()
        except OSError:
            pass
        return default

    def _cfg_max_visits(self) -> int:
        """Search cap from gtp.cfg (search limits section), default 400."""
        if getattr(self, "_max_visits", None) is None:
            try:
                visits = max(1, int(self._cfg_value("maxVisits", "400") or 400))
            except ValueError:
                visits = 400
            self._max_visits = visits
        return self._max_visits

    def _find_remote(self) -> dict | None:
        try:
            cfg = json.loads((self.folder / "remote.json").read_text(encoding="utf-8"))
            if cfg.get("host") and cfg.get("port"):
                return {"host": str(cfg["host"]), "port": int(cfg["port"])}
        except (OSError, ValueError):
            pass
        return None

    def _find_files(self) -> tuple[Path, Path, Path | None] | None:
        exe = self.folder / "katago.exe"
        if not exe.exists():
            exe = self.folder / "katago"
        if not exe.exists():
            return None
        models = sorted(self.folder.glob("*.bin.gz")) + sorted(self.folder.glob("*.txt.gz"))
        if not models:
            return None
        cfg = self.folder / "gtp.cfg"
        return exe, models[0], cfg if cfg.exists() else None

    # ------------------------------------------------------------------ start
    def start(self) -> bool:
        with self._lock:
            if self.remote_cfg is not None:
                return self._start_remote()
            return self._start_local()

    def _start_remote(self) -> bool:
        if self._sock is not None:
            return True
        host, port = self.remote_cfg["host"], self.remote_cfg["port"]
        try:
            sock = socket.create_connection((host, port), timeout=10)
            sock.settimeout(None)
        except OSError as exc:
            self.available = False
            raise RuntimeError(f"无法连接远程 KataGo {host}:{port}（{exc}）") from exc
        self._sock = sock
        self._lines = queue.Queue()
        self._reader = threading.Thread(target=self._read_socket, daemon=True)
        self._reader.start()
        self.version = self.cmd("version", timeout=180).splitlines()[0].strip()
        self.model = "remote"
        self._setup_session()
        self.available = True
        return True

    def _start_local(self) -> bool:
        with self._lock:
            if self.proc and self.proc.poll() is None:
                return True
            found = self._find_files()
            if found is None:
                self.available = False
                return False
            exe, model, cfg = found
            cmd = [str(exe), "gtp", "-model", str(model)]
            if cfg:
                cmd = [str(exe), "gtp", "-config", str(cfg), "-model", str(model)]
            self._lines = queue.Queue()
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._reader = threading.Thread(target=self._read_loop, daemon=True)
            self._reader.start()
            self.version = self.cmd("version", timeout=90).splitlines()[0].strip()
            self.model = model.name
            self._setup_session()
            self.available = True
            return True

    def _setup_session(self):
        # reportAnalysisWinratesAs is non-overridable via GTP; read it from gtp.cfg.
        self._winrate_black = str(
            self._cfg_value("reportAnalysisWinratesAs", "SIDETOMOVE")
        ).upper() == "BLACK"
        try:
            self.cmd(f"kata-set-param maxVisits {self._cfg_max_visits()}", timeout=10)
        except Exception:
            pass
        try:
            self.cmd("kata-set-rules chinese", timeout=10)
        except Exception:
            pass
        self.cmd("boardsize 19")
        self.cmd("komi 6.5")
        self._position_key = None
        self._pos_grid = None
        self._pondering = False
        self.restart_count += 1

    def ensure_alive(self) -> bool:
        if self.remote_cfg is not None:
            if self._sock is None:
                return self.start()
            return True
        if self.proc is not None and self.proc.poll() is not None:
            self.close()
        if self.proc is None:
            return self.start()
        return True

    def _read_loop(self):
        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            self._lines.put(line.rstrip("\r\n"))
        self._lines.put(None)  # EOF marker

    def _read_socket(self):
        assert self._sock is not None
        buf = b""
        try:
            while True:
                chunk = self._sock.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    self._lines.put(line.decode("utf-8", errors="replace").rstrip("\r"))
        except OSError:
            pass
        self._lines.put(None)  # EOF marker

    def _send(self, text: str):
        """Write one GTP line to either the local process or the remote bridge."""
        if self.remote_cfg is not None:
            if not self._sock:
                raise RuntimeError("KataGo remote not started")
            self._sock.sendall((text + "\n").encode("utf-8"))
        else:
            if not self.proc or not self.proc.stdin:
                raise RuntimeError("KataGo not started")
            self.proc.stdin.write(text + "\n")
            self.proc.stdin.flush()

    def cmd(self, text: str, timeout: float = 30.0) -> str:
        self._send(text)
        buf = []
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self._lines.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty as exc:
                raise TimeoutError(f"KataGo timeout: {text}") from exc
            if line is None:
                raise RuntimeError("KataGo 连接已断开") if self.remote_cfg is not None else RuntimeError("KataGo process exited")
            if line == "":
                # A running kata-analyze ends with a blank line before our reply.
                if self._pondering:
                    self._pondering = False
                continue
            if line.startswith("=") or line.startswith("?"):
                # Consume the blank line terminating this GTP response so the
                # stream is clean before a subsequent kata-analyze (which itself
                # terminates on a blank line).
                try:
                    if self._lines.get(timeout=0.1) == "" and self._pondering:
                        self._pondering = False
                except queue.Empty:
                    pass
                return "\n".join(buf).strip() or line.lstrip("=? ").strip()
            if line.strip():
                buf.append(line.strip())

    def _sync_position(self, board: Board):
        key = (board.size, board.grid.tobytes(), board.komi)
        if key == self._position_key:
            return
        # Incremental sync: if the new position only ADDS stones to the previous
        # one (the common "opponent moved" case), just play the new stones so
        # KataGo keeps its search tree warm instead of a cold clear_board replay.
        incremental = (
            self._pos_grid is not None
            and self._pos_grid.shape == board.grid.shape
            and bool(np.any(self._pos_grid != board.grid))
            and not np.any((self._pos_grid != 0) & (self._pos_grid != board.grid))
        )
        if incremental:
            self.cmd(f"komi {board.komi}")
            for y in range(board.size):
                for x in range(board.size):
                    old, new = int(self._pos_grid[y, x]), int(board.grid[y, x])
                    if old != new:
                        color = "B" if new == BLACK else "W"
                        self.cmd(f"play {color} {coord_to_sgf(x, y, board.size)}")
        else:
            self.cmd(f"boardsize {board.size}")
            self.cmd(f"komi {board.komi}")
            self.cmd("clear_board")
            for y in range(board.size):
                for x in range(board.size):
                    v = int(board.grid[y, x])
                    if v in (BLACK, WHITE):
                        color = "B" if v == BLACK else "W"
                        self.cmd(f"play {color} {coord_to_sgf(x, y, board.size)}")
        self._position_key = key
        self._pos_grid = board.grid.copy()

    def ponder(self, color: int):
        """Keep searching the current position in the background (tree warming).

        Sends a kata-analyze bounded by gtp.cfg maxVisits; it is interrupted
        automatically by the next command (or a bare newline).
        """
        if self._pondering or (self.remote_cfg is not None and self._sock is None):
            return
        try:
            c = "B" if color == BLACK else "W"
            self._send(f"kata-analyze {c} 100")
            ack = self._lines.get(timeout=2.0)
            if ack is None or ack.startswith("?"):
                raise RuntimeError(f"kata-analyze ponder failed: {ack}")
            if ack.startswith("="):
                self._pondering = True
        except Exception:
            self._pondering = False

    def _analyze(self, color_str: str, top_k: int, time_limit: float) -> list[MoveSuggestion]:
        """Stream kata-analyze lines and parse all ranked moves with winrates/visits.

        KataGo's kata-analyze accepts only [player] [interval] and documented
        key-value pairs (maxmoves, minmoves, ...); search limits such as
        maxVisits/maxTime come from gtp.cfg or `kata-set-param`. The command
        answers with '=' immediately, streams 'info move ...' lines (possibly
        several moves per line), and ends its response with a blank line when
        interrupted by a new command or a bare newline.
        """
        best: dict[str, dict] = {}
        prev_active = getattr(self, "_pondering", False)
        report = max(10, int(time_limit * 100) // 2)  # centiseconds between reports
        self._send(f"kata-analyze {color_str} {report} maxmoves {max(1, top_k)}")
        self._pondering = True
        seen_ack = False
        interrupted = False
        interrupt_time = 0.0
        deadline = time.monotonic() + time_limit
        while True:
            if interrupted:
                wait = 2.0 - (time.monotonic() - interrupt_time)
                if wait <= 0:
                    self._pondering = False
                    raise TimeoutError("kata-analyze timeout")
            else:
                wait = deadline - time.monotonic()
                if wait <= 0:
                    try:
                        self._send("")  # bare newline interrupts kata-analyze
                    except Exception:
                        pass
                    interrupted = True
                    interrupt_time = time.monotonic()
                    wait = 2.0
            try:
                line = self._lines.get(timeout=max(0.05, wait))
            except queue.Empty:
                if not interrupted:
                    try:
                        self._send("")
                    except Exception:
                        pass
                    interrupted = True
                    interrupt_time = time.monotonic()
                    continue
                self._pondering = False
                raise TimeoutError("kata-analyze timeout")
            if line is None:
                self._pondering = False
                raise RuntimeError("KataGo 连接已断开" if self.remote_cfg is not None else "KataGo process exited")
            if line == "":
                if not seen_ack and prev_active:
                    prev_active = False  # blank line ending the previous analyze
                    continue
                self._pondering = False
                break
            if line.startswith("?"):
                self._pondering = False
                raise RuntimeError(f"kata-analyze failed: {line.strip()}")
            if line.startswith("="):
                seen_ack = True
                continue
            if not seen_ack or not line.startswith("info "):
                continue  # stale info lines from an interrupted analyze
            # KataGo packs multiple moves into one 'info' line.
            for chunk in re.split(r"(?<!\S)info\s+", line.strip()):
                parts = chunk.split()
                if len(parts) < 2 or parts[0].lower() != "move":
                    continue
                try:
                    mv = parts[1].upper()
                    wr = float(parts[parts.index("winrate") + 1]) if "winrate" in parts else 0.5
                    visits = int(parts[parts.index("visits") + 1]) if "visits" in parts else 0
                    lead = float(parts[parts.index("scoreLead") + 1]) if "scoreLead" in parts else 0.0
                except (IndexError, ValueError):
                    continue
                prev = best.get(mv)
                if prev is None or visits >= prev["visits"]:
                    best[mv] = {"winrate": wr, "visits": visits, "scoreLead": lead}
        if not best:
            return []
        ranked = sorted(best.items(), key=lambda kv: kv[1]["visits"], reverse=True)[:top_k]
        total = sum(v["visits"] for _, v in ranked) or 1
        color = self._to_move_color
        out = []
        for token, data in ranked:
            if token in ("PASS", "RESIGN") or len(token) < 2:
                continue
            x, y = sgf_to_coord(token, self._board_size)
            wr = data["winrate"]
            if self._winrate_black and color == WHITE:
                wr = 1.0 - wr
            out.append(
                MoveSuggestion(
                    x=x,
                    y=y,
                    color=color,
                    sgf=coord_to_sgf(x, y, self._board_size),
                    score=float(data["visits"]),
                    winrate=round(wr, 3),
                    confidence=round(data["visits"] / total, 3),
                    reason="KataGo 推荐",
                    details={
                        "engine": "KataGo",
                        "visits": data["visits"],
                        "scoreLead": round(data["scoreLead"], 1),
                        "version": self.version,
                    },
                )
            )
        return out

    def _genmove_fallback(self, color_str: str, time_limit: float) -> list[MoveSuggestion]:
        reply = self.cmd(f"genmove {color_str}", timeout=60).strip()
        token = reply.split()[0].upper() if reply else ""
        if token in ("PASS", "RESIGN") or len(token) < 2:
            return []
        x, y = sgf_to_coord(token, self._board_size)
        return [
            MoveSuggestion(
                x=x,
                y=y,
                color=self._to_move_color,
                sgf=coord_to_sgf(x, y, self._board_size),
                score=0.0,
                winrate=0.5,
                confidence=1.0,
                reason="KataGo 推荐",
                details={"engine": "KataGo (genmove)", "version": self.version},
            )
        ]

    def suggest_moves(self, board: Board, color: int, top_k: int = 5, time_limit: float = 1.5) -> list[MoveSuggestion]:
        if not self.ensure_alive():
            return []
        with self._lock:
            try:
                self._sync_position(board)
                self._board_size = board.size
                self._to_move_color = color
                c = "B" if color == BLACK else "W"
                try:
                    out = self._analyze(c, top_k, time_limit)
                    if out:
                        return out
                except Exception:
                    pass
                return self._genmove_fallback(c, time_limit)
            except Exception:
                # Watchdog: kill broken process so the next cycle restarts cleanly
                self.close()
                return []

    def close(self):
        with self._lock:
            if self._sock:
                try:
                    self._sock.sendall(b"quit\n")
                except OSError:
                    pass
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
            if self.proc:
                try:
                    self.cmd("quit", timeout=2)
                except Exception:
                    pass
                try:
                    self.proc.kill()
                except Exception:
                    pass
                self.proc = None
            self._position_key = None
            self._pos_grid = None
            self._pondering = False
