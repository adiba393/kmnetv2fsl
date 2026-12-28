#!/bin/bash
# Repeats the matched controls: two processes, one per processor core. Needs about 6 GB of disk space.
# New runs go to repeat/ (another folder: bash start.sh FOLDER); the published results in out/ are not touched.
# Safe to run again at any time: downloads and finished runs are kept, and a process that is still running is left alone.
set -e
cd "$(dirname "$0")"; HERE=$PWD; OUT=${1:-repeat}
# 1. Python 3.11 with TensorFlow 2.15 (packages from PyPI)
if [ ! -x env/bin/python ]; then
  PK="tensorflow-cpu==2.15.1 numpy<2 h5py pillow scipy matplotlib"
  if command -v uv > /dev/null; then uv venv -q --python 3.11 env && VIRTUAL_ENV=$HERE/env uv pip install -q $PK
  else python3.11 -m venv env && env/bin/python -m pip install -q $PK; fi
fi
P=env/bin/python
# 2. public images and ImageNet weights (2.7 GB, listed in downloads.txt with size and checksum)
mkdir -p raw data "$OUT/runs"
while IFS=$'\t' read -r url name size sum; do
  [ -f "raw/$name" ] && [ "$(stat -L -c %s "raw/$name")" = "$size" ] && continue
  echo "loading $name"; curl -sS -L --retry 5 -C - -o "raw/$name" "$url"
  [ "$(stat -L -c %s "raw/$name")" = "$size" ] || { echo "download incomplete: $name (run this script again)"; exit 1; }
  [ -z "$sum" ] || [ "$(md5sum "raw/$name" | cut -d' ' -f1)" = "${sum#md5:}" ] || { echo "wrong checksum: $name"; exit 1; }
done < downloads.txt
# 3. samples for the training (once, a few minutes)
{ [ -f data/crc.npz ] && [ -f data/pcam.npz ]; } || $P 3_small_study.py prepare --raw raw --data data
[ -f data/k16.npz ] || $P 3_small_study.py prepare3 --raw raw --data data
for f in densenet121 vgg19; do [ -f data/${f}_weights_tf_dim_ordering_tf_kernels_notop.h5 ] || cp raw/${f}_weights_tf_dim_ordering_tf_kernels_notop.h5 data/; done
# 4. the two processes, independent of this shell
alive() { [ -f worker_$1.pid ] && grep -qa 3_small_study "/proc/$(cat worker_$1.pid)/cmdline" 2> /dev/null; }
alive 0 || alive 1 || rm -f "$OUT"/runs/*/lock
for c in 0 1; do
  if alive $c; then echo "process $c is already running"; continue; fi
  OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=3 \
  setsid nohup taskset -c $c $P 3_small_study.py run --data data --out "$OUT" >> worker_$c.log 2>&1 < /dev/null &
  echo $! > worker_$c.pid; echo "process $c started"; sleep 3
done
echo "progress: tail worker_0.log worker_1.log; what is left: $P 3_small_study.py list --data data --out "$OUT" | tail -1"
