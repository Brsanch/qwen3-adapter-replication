#!/bin/bash
# Typeset in a clean directory. Do not replace an existing manuscript on failure.
set -euo pipefail
cd "$(dirname "$0")/../paper/revision"
tmp=$(mktemp -d)
trap 'rm -f "$tmp"/main.{aux,log,out,pdf} "$tmp"/pass{0,1,2,3}.{log,txt}; rmdir "$tmp"' EXIT
export SOURCE_DATE_EPOCH=1797292800 FORCE_SOURCE_DATE=1
for i in 0 1 2 3; do
    pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode \
      -output-directory="$tmp" main.tex > "$tmp/pass$i.txt" || { tail -30 "$tmp/pass$i.txt"; exit 1; }
    cp "$tmp/main.log" "$tmp/pass$i.log"
    if (( i )) && grep -E 'Warning|Overfull|Underfull|^!' "$tmp/pass$i.log"; then
        echo "Typesetting diagnostic on pass $i" >&2
        exit 1
    fi
done
cp "$tmp/main.pdf" main.pdf
echo "Three clean passes after reference initialization."
