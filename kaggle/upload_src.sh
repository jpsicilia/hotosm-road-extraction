#!/usr/bin/env bash
# Package src/roadseg + data/derived/train_mosaic.csv as the PRIVATE Kaggle dataset
# pablosicilia/hotosm-roadseg-src, then create it (first time) or add a new version.
# Needs the Kaggle CLI (>= 1.8 for access tokens; the one in .venv is preferred) and one credential:
# KAGGLE_API_TOKEN, ~/.kaggle/access_token(.txt) or the legacy ~/.kaggle/kaggle.json. Never prints the token.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -x .venv/bin/kaggle ]]; then
  kaggle() { .venv/bin/kaggle "$@"; }
fi
if [[ -z "${KAGGLE_API_TOKEN:-}" && ! -f ~/.kaggle/access_token && ! -f ~/.kaggle/access_token.txt \
      && ! -f ~/.kaggle/kaggle.json ]]; then
  echo "No Kaggle credential: set KAGGLE_API_TOKEN or create ~/.kaggle/access_token (chmod 600)" \
       "from kaggle.com > Settings > API." >&2
  exit 1
fi
if [[ -n "$(git status --porcelain src)" ]]; then
  echo "src/ has uncommitted changes; commit first so VERSION identifies the code." >&2
  exit 1
fi

OUT=build/kaggle-src
rm -rf "$OUT"
mkdir -p "$OUT/derived"
cp -r src/roadseg "$OUT/roadseg"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
cp data/derived/train_mosaic.csv "$OUT/derived/"
git rev-parse HEAD > "$OUT/VERSION"
cat > "$OUT/dataset-metadata.json" <<'EOF'
{
  "title": "hotosm-roadseg-src",
  "id": "pablosicilia/hotosm-roadseg-src",
  "licenses": [{"name": "other"}]
}
EOF

if kaggle datasets status pablosicilia/hotosm-roadseg-src >/dev/null 2>&1; then
  kaggle datasets version -p "$OUT" --dir-mode zip -m "roadseg $(cat "$OUT/VERSION" | cut -c1-7)"
else
  # Private by default (no --public flag).
  kaggle datasets create -p "$OUT" --dir-mode zip
fi
echo "Uploaded roadseg $(cut -c1-7 "$OUT/VERSION")."
