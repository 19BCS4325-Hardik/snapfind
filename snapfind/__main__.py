"""Run with: python -m snapfind  [--port 8000] [--no-browser]"""
import sys

if sys.version_info < (3, 11):
    sys.exit(f"SnapFind needs Python 3.11 or newer (this is {sys.version.split()[0]}). "
             "Install Python 3.12 from python.org, delete the .venv folder, and run ./run.sh again.")

import argparse
import logging
import socket
import threading
import time
import webbrowser

import uvicorn


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, port)) != 0


def _open_when_ready(host: str, port: int, url: str, timeout: float = 120):
    """Open the browser only once the server accepts connections."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _port_free(host, port):
            webbrowser.open(url)
            return
        time.sleep(0.3)


def main():
    ap = argparse.ArgumentParser(prog="snapfind")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--download-model", action="store_true",
                    help="download the visual model (one time, ~1.5 GB) and exit")
    args = ap.parse_args()

    if args.download_model:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        from snapfind import clip_model

        print(f"Making sure the visual model ({clip_model.model_id()}) is downloaded "
              "(one time, about 1.5 GB; later starts work offline)...")
        clip_model.download()
        print("Visual model ready.")
        return

    if not _port_free(args.host, args.port):
        sys.exit(f"Port {args.port} is already in use (is SnapFind already running in another window?).\n"
                 f"Stop it, or start on another port:  ./run.sh --port {args.port + 1}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    url = f"http://localhost:{args.port}"
    print("Starting SnapFind...")
    from snapfind import server  # noqa: F401  (import errors show up here, before the browser opens)

    if not args.no_browser:
        threading.Thread(target=_open_when_ready, args=(args.host, args.port, url), daemon=True).start()
    print(f"SnapFind running at {url}  (keep this window open; Ctrl+C to stop)")
    uvicorn.run("snapfind.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
