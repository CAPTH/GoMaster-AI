"""KataGo GTP over TCP bridge — run this on a cloud GPU notebook (e.g. ModelScope).

Protocol: raw TCP, each GTP command is one line; KataGo's stdout lines are
streamed back verbatim. Single client at a time (the newest connection wins).

Usage:
    python katago_server.py                # auto-locates katago + model in same dir
    python katago_server.py --port 9494    # custom port
    python katago_server.py --katago ./katago --model ./kata1-xxx.bin.gz --threads 4
"""

import argparse
import socket
import subprocess
import sys
import threading
from pathlib import Path

PORT_DEFAULT = 9494


def find_paths(base: Path):
    katago = None
    for name in ("katago.exe", "katago"):
        cand = base / name
        if cand.exists():
            katago = cand
            break
    models = sorted(base.glob("*.bin.gz")) + sorted(base.glob("*.txt.gz"))
    model = models[0] if models else None
    cfg = base / "gtp.cfg"
    return katago, model, (cfg if cfg.exists() else None)


def serve_client(conn: socket.socket, katago: Path, model: Path, cfg: Path | None, threads: int):
    cmd = [str(katago), "gtp", "-model", str(model), "-override-config",
           f"numSearchThreads={threads},ponder=false"]
    if cfg:
        cmd += ["-config", str(cfg)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                            errors="replace")
    print(f"[server] client {conn.getpeername()} connected, starting {katago.name} "
          f"(threads={threads})", flush=True)

    stop = threading.Event()

    def pump_output():
        try:
            for line in proc.stdout:
                conn.sendall(line.encode("utf-8", errors="replace"))
        except OSError:
            pass
        stop.set()
        try:
            proc.kill()
        except OSError:
            pass

    def pump_input():
        try:
            for chunk in conn.makefile("r", encoding="utf-8", errors="replace", newline="\n"):
                if stop.is_set():
                    break
                proc.stdin.write(chunk if chunk.endswith("\n") else chunk + "\n")
                proc.stdin.flush()
        except OSError:
            pass
        stop.set()
        try:
            proc.kill()
        except OSError:
            pass

    t_out = threading.Thread(target=pump_output, daemon=True)
    t_in = threading.Thread(target=pump_input, daemon=True)
    t_out.start()
    t_in.start()
    t_in.join()
    stop.set()
    try:
        proc.kill()
    except OSError:
        pass
    conn.close()
    print("[server] client disconnected, KataGo stopped", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT_DEFAULT)
    ap.add_argument("--katago", default=None, help="katago dir (or exe path)")
    ap.add_argument("--model", default=None, help="*.bin.gz network path")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    base = Path(args.katago) if args.katago else Path(__file__).resolve().parent
    if base.is_file():
        katago, model, cfg = base, None, None
        base = base.parent
    else:
        katago, model, cfg = find_paths(base)
    if args.model:
        model = Path(args.model)
    if katago is None or model is None:
        sys.exit(f"[server] katago/model not found in {base}. Put the katago binary and "
                 "a *.bin.gz model there, or pass --katago/--model.")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", args.port))
    srv.listen(2)
    print(f"[server] listening on 0.0.0.0:{args.port}  katago={katago}  model={model.name}",
          flush=True)
    while True:
        conn, _addr = srv.accept()
        threading.Thread(target=serve_client,
                         args=(conn, katago, model, cfg, args.threads), daemon=True).start()


if __name__ == "__main__":
    main()
