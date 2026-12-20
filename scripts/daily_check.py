"""Daily health check: compile every Python file and append one line to docs/daily-log.md.

Run by .github/workflows/daily-log.yml. Writes nothing if today's entry already exists,
or if it is earlier than DAILY_HOUR in DAILY_TZ (so a twice-a-day UTC schedule lands at 10:00 local).
Prints "changed=true|false" for the workflow.
"""
import os
import py_compile
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "docs" / "daily-log.md"
TZ = ZoneInfo(os.environ.get("DAILY_TZ", "Europe/Berlin"))
HOUR = int(os.environ.get("DAILY_HOUR", "10"))
FORCE = os.environ.get("DAILY_FORCE") == "1"  # manual runs skip the time check


def main() -> int:
    now = datetime.now(TZ)
    today = now.strftime("%Y-%m-%d")
    text = LOG.read_text() if LOG.exists() else "# Daily log\n\nOne line per day from an automated health check.\n\n"

    if f"| {today} |" in text or (now.hour < HOUR and not FORCE):
        print("changed=false")
        return 0

    files = sorted(p for p in (ROOT / "snapfind").rglob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    lines, failed = 0, []
    for f in files:
        lines += len(f.read_text().splitlines())
        try:
            py_compile.compile(str(f), doraise=True)
        except py_compile.PyCompileError:
            failed.append(f.relative_to(ROOT).as_posix())

    if "| Date |" not in text:
        text += "| Date | Python files | Lines | Compile check |\n|---|---|---|---|\n"
    status = "all OK" if not failed else "failed: " + ", ".join(failed)
    text += f"| {today} | {len(files)} | {lines} | {status} |\n"
    LOG.parent.mkdir(exist_ok=True)
    LOG.write_text(text)
    print("changed=true")
    return 0


if __name__ == "__main__":
    sys.exit(main())
