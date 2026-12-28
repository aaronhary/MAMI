#!/usr/bin/env bash
# One-shot setup on a new Mac: Python package (into the active env) + web UI build.
#   conda create -n mami-lab python=3.12 -y && conda activate mami-lab   (or: uv venv -p 3.12 && source .venv/bin/activate)
#   tools/setup.sh            then: mami-lab serve --mock
set -euo pipefail
cd "$(dirname "$0")/.."

py="${PYTHON:-python}"
ver=$("$py" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
case "$ver" in
  3.12|3.13) ;;
  *) echo "Python $ver is active; MAMI Lab needs 3.12+ (lerobot 0.7.1). Activate a 3.12 env first." >&2; exit 1 ;;
esac
if [ -z "${CONDA_PREFIX:-}${VIRTUAL_ENV:-}" ]; then
  echo "No conda env or venv is active: refusing to pip install into the system Python." >&2
  exit 1
fi
command -v npm >/dev/null || { echo "npm not found: install Node 20+ (brew install node)." >&2; exit 1; }

echo "==> pip install -e .[dev]  ($py $ver)"
"$py" -m pip install -e ".[dev]"

echo "==> building the web UI (frontend/dist)"
(cd frontend && npm ci && npm run build)

echo
echo "Done. Try:  mami-lab serve --mock      then open http://localhost:8000"
