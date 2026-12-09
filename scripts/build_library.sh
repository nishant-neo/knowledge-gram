#!/usr/bin/env bash
# Build the library site: a landing page plus both books.
#
#   scripts/build_library.sh              build into ./site
#   scripts/build_library.sh --serve      build into ./.preview and serve it at
#                                         http://127.0.0.1:8000/knowledge-gram/
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
  if [ -x .venv-docs/bin/python ]; then PYTHON=.venv-docs/bin/python; else PYTHON=python; fi
fi

serve=false
out=site
if [ "${1:-}" = "--serve" ]; then
  serve=true
  # Mirror the GitHub Pages project path so the books' links back to the library work.
  out=.preview/knowledge-gram
fi

rm -rf "$out"
mkdir -p "$out"

"$PYTHON" -m mkdocs build --strict -f mkdocs.yml -d "$out/pytorch-optimization"
"$PYTHON" -m mkdocs build --strict -f mkdocs-interviews.yml -d "$out/interviews"
cp landing/index.html "$out/index.html"
touch "$out/.nojekyll"

echo "Library built in $out"

if $serve; then
  echo "Serving at http://127.0.0.1:8000/knowledge-gram/ (Ctrl+C to stop)"
  "$PYTHON" -m http.server 8000 --bind 127.0.0.1 --directory .preview
fi
