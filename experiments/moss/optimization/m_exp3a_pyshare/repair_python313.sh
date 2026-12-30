#!/usr/bin/env bash
set -euo pipefail

# M-Exp 3A Python 3.13 runtime recovery for an existing PyShare environment.
# This installs a Python runtime only; it does NOT create a virtual environment
# and does NOT install/upgrade Python packages inside PyShare.

PYSHARE="/home/kali/.pyshare/environments/drama3-airllm"
PROJECT="/home/kali/Desktop/Drama3-AirLLM"
LOGDIR="$PROJECT/experiments/moss_m_exp3a/environment_recovery"
mkdir -p "$LOGDIR"

exec > >(tee -a "$LOGDIR/python313_recovery.log") 2>&1

echo "=== M-Exp 3A Python 3.13 recovery ==="
date
echo "PyShare: $PYSHARE"

echo
echo "=== Current symlinks and runtime state ==="
ls -la "$PYSHARE/bin/python"* || true
ls -ld "$PYSHARE/lib/python3.13" "$PYSHARE/lib/python3.14" 2>/dev/null || true
python3 --version || true
command -v python3 || true
cat /etc/os-release || true
df -h "$PROJECT" "$HOME" || true

echo
echo "=== Check package-manager availability (no install yet) ==="
apt-cache policy python3.13 python3.13-minimal libpython3.13-stdlib libpython3.13 2>/dev/null || true

if ! command -v python3.13 >/dev/null 2>&1; then
    echo
    echo "Python 3.13 is not currently on PATH."
    echo "Attempting the distro package route only if apt has a candidate."
    CANDIDATE="$(apt-cache policy python3.13 2>/dev/null | awk '/Candidate:/ {print $2; exit}')"
    if [[ -n "${CANDIDATE:-}" && "$CANDIDATE" != "(none)" ]]; then
        echo "Found distro candidate: $CANDIDATE"
        echo "Installing runtime packages. This does not install Python packages into PyShare."
        sudo apt-get update
        sudo apt-get install -y python3.13 python3.13-minimal libpython3.13-stdlib
    else
        echo "No distro Python 3.13 candidate found."
        echo "Do not repoint PyShare to Python 3.14."
        echo "Use the documented source-build fallback in the accompanying README."
        exit 20
    fi
fi

PY313="$(command -v python3.13)"
echo "Resolved Python 3.13: $PY313"
"$PY313" --version
"$PY313" - <<'PY'
import sys, sysconfig, platform
print("executable:", sys.executable)
print("version:", sys.version)
print("SOABI:", sysconfig.get_config_var("SOABI"))
print("platform:", platform.platform())
PY

echo
echo "=== Check PyShare package ABI before changing links ==="
find "$PYSHARE/lib" -maxdepth 3 -type f \( -name '*cpython-313*.so' -o -name '*cpython-314*.so' \) | head -40 || true
echo
echo "Current Python link targets:"
readlink "$PYSHARE/bin/python" || true
readlink "$PYSHARE/bin/python3.13" || true

echo
echo "=== Repair only the interpreter links ==="
# Do not change lib/python3.13, package files, or package versions here.
# The existing PyShare layout is expected to contain CPython 3.13 extensions.
mkdir -p "$PYSHARE/bin"
ln -sfn "$PY313" "$PYSHARE/bin/python3.13"
ln -sfn python3.13 "$PYSHARE/bin/python"

echo
echo "=== Verify imports in PyShare ==="
"$PYSHARE/bin/python" - <<'PY'
import sys
print("python:", sys.executable)
print("version:", sys.version)
for name in ("numpy", "torch", "scipy", "safetensors"):
    try:
        mod = __import__(name)
        print(name, getattr(mod, "__version__", "version-unavailable"), "OK")
    except Exception as exc:
        print(name, "IMPORT FAILED:", repr(exc))
        raise
try:
    import torch
    print("torch CUDA build:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        x = torch.randn((256, 256), device="cuda")
        y = x @ x
        torch.cuda.synchronize()
        print("CUDA matmul:", float(y[0, 0]))
        del x, y
        torch.cuda.empty_cache()
except Exception as exc:
    print("CUDA verification failed:", repr(exc))
    raise
PY

echo
echo "=== Verify protected DRAMA3 hashes ==="
cd "$PROJECT"
sha256sum src/drama3_optimized_engine.py src/inference.py src/dac_codec.py
echo "Compare these values with the known protected hashes in the project notes."
echo "Recovery finished. Review the log before launching experiments."
