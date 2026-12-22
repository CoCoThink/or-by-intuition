#!/usr/bin/env bash
# 提交前的全部源码检查。各项互不依赖，并行运行；任一项失败则整体失败。
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
py="${PYTHON:-python3}"; log="$(mktemp -d)"; trap 'rm -rf -- "$log"' EXIT
names=(check_book_contract.py "build_generated.py --check" check_teaching_claims.py check_algorithms.py "run_experiments.py --check")
pids=()
for i in "${!names[@]}"; do "$py" ${names[$i]} >"$log/$i" 2>&1 & pids+=($!); done
bad=0
for i in "${!names[@]}"; do
  if wait "${pids[$i]}"; then echo "✓ ${names[$i]}"; else echo "✗ ${names[$i]}"; bad=1; fi
  sed 's/^/    /' "$log/$i"
done
exit $bad
