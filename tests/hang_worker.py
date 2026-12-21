"""Worker functions used by the tests to simulate a decoder that hangs or crashes on one file."""
import os
import time


def process(path: str) -> dict:
    if "hang" in path:
        time.sleep(600)
    if "crash" in path:
        os._exit(1)
    return {"text": path}
