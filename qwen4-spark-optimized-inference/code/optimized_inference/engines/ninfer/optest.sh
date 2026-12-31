#!/usr/bin/env bash
# B1 kernel check before the 34 GB download: build NInfer's own op tests (dgx-spark-ops preset: no engine, no apps)
# for the MoE, quant, linear and attention families, then run every case of each, with no network.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; SRC="$HERE/../../src/ninfer"; IMG=ninfer-build:13.4.3
T="ninfer_moe_test ninfer_native_weight_codec_test ninfer_mhc_test ninfer_kv_cache_append_test ninfer_softmax_attention_test ninfer_sampling_test"
docker run --rm --gpus all --network none --user "$(id -u):$(id -g)" -v "$SRC:/src" -w /src "$IMG" bash -c "
  cmake --preset dgx-spark-ops >/dev/null && cmake --build build/dgx-spark-ops --target $T -j 16 2>&1 | tail -2
  for t in $T; do
    b=\$(find build/dgx-spark-ops -name \$t -type f -perm -u+x | head -1)
    [ -z \"\$b\" ] && { echo \"MISSING \$t\"; continue; }
    s=\$(date +%s); \$b > /tmp/\$t.log 2>&1; rc=\$?; e=\$(( \$(date +%s) - s ))
    echo \"RESULT \$t rc=\$rc \${e}s cases=\$(\$b --list 2>/dev/null | wc -l) \$(grep -ciE 'fail|error' /tmp/\$t.log) fail/error-lines; tail: \$(tail -1 /tmp/\$t.log | cut -c1-120)\"
  done"
