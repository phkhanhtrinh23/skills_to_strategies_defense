#!/usr/bin/env bash
# Download the benchmark datasets and write data/raw/<dataset>/interactions.tsv.
#
# Usage: scripts/prepare_datasets.sh [ml-100k] [ml-1m] [douban]   (default: all three)
# Environment: PYTHON (default: python), DOWNLOAD_DIR (default: data/downloads),
#              DATA_ROOT (default: data/raw).
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-data/downloads}"
DATA_ROOT="${DATA_ROOT:-data/raw}"

url_for() {
  case "$1" in
    ml-100k) echo "https://files.grouplens.org/datasets/movielens/ml-100k.zip" ;;
    ml-1m) echo "https://files.grouplens.org/datasets/movielens/ml-1m.zip" ;;
    douban) echo "http://shichuan.org/dataset/Semantic_Path.zip" ;;
    *) echo "unknown dataset: $1 (choose ml-100k, ml-1m, douban)" >&2; return 1 ;;
  esac
}

datasets=("$@")
if [ ${#datasets[@]} -eq 0 ]; then
  datasets=(ml-100k ml-1m douban)
fi

mkdir -p "$DOWNLOAD_DIR"
for dataset in "${datasets[@]}"; do
  url="$(url_for "$dataset")"
  archive="$DOWNLOAD_DIR/$(basename "$url")"
  if [ ! -f "$archive" ]; then
    echo "Downloading $dataset from $url"
    curl -fL --retry 3 -o "$archive.part" "$url"
    mv "$archive.part" "$archive"
  fi
  # prepare-data verifies the archive checksum and the published dataset counts.
  PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m sps.cli prepare-data \
    --dataset "$dataset" --archive "$archive" --root "$DATA_ROOT"
done
