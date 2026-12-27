#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${SPATIALBENCH_PYTHON:-$PWD/.venv/bin/python}"
[[ -x "$PY" ]] || PY=python3
archive=data/cache/rgbd_dataset_freiburg1_desk.tgz
url=https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz
mkdir -p data/cache data/datasets
if [[ ! -s "$archive" ]]; then
    curl --fail --location --retry 3 --connect-timeout 30 -C - "$url" -o "$archive.part"
    mv "$archive.part" "$archive"
fi
"$PY" -m spatialbench.rgbd.data unpack "$archive"

