#!/usr/bin/env bash
# 本地与 CI 共用的构建入口：先刷新生成文件，再用 latexmk 编译整书。
# PYTHON 指定解释器；BOOK_BUILD_DIR 指定输出目录（默认 book/build）。
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
out="${BOOK_BUILD_DIR:-$root/book/build}"
[[ "$out" == /* ]] || out="$root/$out"
mkdir -p -- "$out"
# 同一输出目录一次只允许一个构建，并发写入会损坏 PDF
exec 9>"$out/.lock"
if command -v flock >/dev/null; then flock 9; fi
"${PYTHON:-python3}" "$root/scripts/build_generated.py"
cd -- "$root/book"
latexmk -lualatex -interaction=nonstopmode -halt-on-error -file-line-error "-outdir=$out" "$@" main.tex
echo "PDF: $out/main.pdf"
