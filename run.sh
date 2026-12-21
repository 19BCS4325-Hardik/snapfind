#!/bin/sh
# Start SnapFind. On first run this finds Python 3.11+, creates .venv and installs the requirements.
cd "$(dirname "$0")" || exit 1

python_ok() {  # true if $1 is Python 3.11 or newer
  "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null
}

# 1. Find a suitable Python. macOS's built-in python3 is 3.9, which is too old.
#    3.12 first: it has PyTorch builds for both Apple Silicon and Intel Macs.
PY=""
for cand in python3.12 python3.11 python3.13 \
            /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3.13 \
            /usr/local/bin/python3.12 /usr/local/bin/python3.11 /usr/local/bin/python3.13 \
            /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
            /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \
            /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 \
            python3; do
  if command -v "$cand" >/dev/null 2>&1 && python_ok "$cand"; then PY="$cand"; break; fi
done

if [ -z "$PY" ]; then
  echo ""
  echo "SnapFind needs Python 3.11 or newer, but only found: $(python3 --version 2>&1)"
  echo ""
  echo "Install Python 3.12, then run ./run.sh again:"
  echo "  - Download it from https://www.python.org/downloads/macos/  (easiest), or"
  echo "  - with Homebrew:  brew install python@3.12"
  echo ""
  exit 1
fi

# 2. (Re)create the virtualenv if it is missing or was made with an old Python.
if [ -x .venv/bin/python ] && ! python_ok .venv/bin/python; then
  echo "Existing .venv uses $(.venv/bin/python --version 2>&1); rebuilding it with $("$PY" --version 2>&1)..."
  rm -rf .venv
fi
if [ ! -x .venv/bin/python ]; then
  echo "Creating .venv with $("$PY" --version 2>&1)..."
  "$PY" -m venv .venv || exit 1
fi

# 3. Install requirements if they changed or a previous install did not finish.
STAMP=.venv/.requirements-installed
if [ ! -f "$STAMP" ] || ! cmp -s requirements.txt "$STAMP"; then
  echo "Installing requirements (first run downloads about 1 GB, this takes a few minutes)..."
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  if ! .venv/bin/python -m pip install -r requirements.txt; then
    echo ""
    echo "Installing the requirements failed (see the error above). Fix it and run ./run.sh again."
    exit 1
  fi
  cp requirements.txt "$STAMP"
fi

# 4. Download the visual model before the first start, so the app doesn't look frozen.
MODEL_STAMP=.venv/.model-downloaded
if [ ! -f "$MODEL_STAMP" ] || ! grep -qx "${SNAPFIND_MODEL:-default}" "$MODEL_STAMP"; then
  if .venv/bin/python -m snapfind --download-model; then
    echo "${SNAPFIND_MODEL:-default}" > "$MODEL_STAMP"
  else
    echo "Could not download the visual model yet (no internet?). SnapFind will retry when it starts."
  fi
fi

exec .venv/bin/python -m snapfind "$@"
