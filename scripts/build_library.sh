#!/usr/bin/env bash
# Build the library site: a landing page, the books and the paper notes.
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
"$PYTHON" -m mkdocs build --strict -f mkdocs-language-modeling.yml -d "$out/language-modeling"
stats=$("$PYTHON" scripts/build_papers.py Papers .papers_docs | tee /dev/stderr | grep "^PAPER_STATS")
"$PYTHON" -m mkdocs build --strict -f mkdocs-papers.yml -d "$out/papers"
# Fill the paper counts on the home page from the converted notes.
set -- $stats
sed -e "s/{{PAPER_COUNT}}/$2/" -e "s/{{TOPIC_COUNT}}/$3/" landing/index.html > "$out/index.html"
touch "$out/.nojekyll"

echo "Library built in $out"

if $serve; then
  if "$PYTHON" -c "import socket,sys; s=socket.socket(); sys.exit(s.connect_ex(('127.0.0.1', 8000)) != 0)"; then
    echo "A server is already running on port 8000; the files it serves are now updated."
    echo "Open http://127.0.0.1:8000/knowledge-gram/ and hard-refresh (Cmd+Shift+R)."
  else
    echo "Serving at http://127.0.0.1:8000/knowledge-gram/ (Ctrl+C to stop)"
    "$PYTHON" -m http.server 8000 --bind 127.0.0.1 --directory .preview
  fi
fi
