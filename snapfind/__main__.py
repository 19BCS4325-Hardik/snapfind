"""Run with: python -m snapfind  [--port 8000] [--no-browser]"""
import argparse
import logging
import threading
import webbrowser

import uvicorn


def main():
    ap = argparse.ArgumentParser(prog="snapfind")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    url = f"http://localhost:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"SnapFind running at {url}  (Ctrl+C to stop)")
    uvicorn.run("snapfind.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
