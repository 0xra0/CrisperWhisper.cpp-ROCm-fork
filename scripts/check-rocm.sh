#!/usr/bin/env bash
set -euo pipefail

echo "CrisperWhisper.cpp ROCm environment check"
echo "=========================================="

fail=0

if command -v hipcc >/dev/null 2>&1; then
    echo "[OK] hipcc: $(command -v hipcc)"
    hipcc --version | head -n2 || true
elif [[ -x /opt/rocm/bin/hipcc ]]; then
    echo "[OK] hipcc: /opt/rocm/bin/hipcc"
    /opt/rocm/bin/hipcc --version | head -n2 || true
else
    echo "[FAIL] hipcc not found"
    fail=1
fi

if command -v rocminfo >/dev/null 2>&1; then
    arch="$(rocminfo 2>/dev/null | sed -n 's/^[[:space:]]*Name:[[:space:]]*\(gfx[0-9a-f]*\).*$/\1/p' | head -n1)"
    if [[ -n "$arch" ]]; then
        echo "[OK] AMD GPU target: $arch"
    else
        echo "[WARN] rocminfo is present but no gfx target was detected"
    fi
else
    echo "[WARN] rocminfo not found; pass --rocm-arch manually"
fi

if command -v rocm-smi >/dev/null 2>&1; then
    echo "[OK] rocm-smi: $(command -v rocm-smi)"
else
    echo "[INFO] rocm-smi not found (not required for compilation)"
fi

if [[ $fail -ne 0 ]]; then
    exit 1
fi
