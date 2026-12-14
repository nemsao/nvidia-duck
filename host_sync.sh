#!/usr/bin/env bash
# Đồng bộ giữa repo trên máy Windows (bản gốc, có git) và máy train. Sửa code ở repo này rồi push, không sửa trên máy train.
#   ./host_sync.sh push                     chép code lên máy train, ghi commit vào SYNCED_FROM (bộ đánh giá ghi lại)
#   ./host_sync.sh pull                     kéo kết quả đánh giá (isaaclab/logs/eval/*.json) về eval/
#   ./host_sync.sh pull-run <exp>/<run>     kéo checkpoint cuối của một lượt train về thư mục checkpoint
# Máy train: MICRODUCK_HOST (mặc định admin@10.238.131.149, ZeroTier). Thư mục checkpoint: MICRODUCK_CKPT_DIR.
set -e
host=${MICRODUCK_HOST:-admin@10.238.131.149}
remote=Documents/Codex/microduck_course
logs=Documents/Codex/isaaclab/logs
here=$(cd "$(dirname "$0")" && pwd)
ckpt_dir=${MICRODUCK_CKPT_DIR:-/d/Chatbot/microduck_checkpoints}
case ${1:-} in
  push)
    commit=$(git -C "$here" rev-parse --short HEAD)
    git -C "$here" diff --quiet HEAD || commit="$commit-dirty"
    tar -C "$here" --exclude=__pycache__ -cf - microduck_course ./*.sh | ssh "$host" "tar -C $remote -xf - && echo $commit > $remote/SYNCED_FROM"
    echo "Đã chép code ($commit) lên $host:$remote" ;;
  pull)
    mkdir -p "$here/eval"
    scp -q "$host:$logs/eval/*.json" "$here/eval/"
    echo "Đã kéo kết quả đánh giá về $here/eval" ;;
  pull-run)
    run=${2:?Thiếu <experiment>/<run>, ví dụ microduck_soccer_drill/2026-12-14_01-32-00_dribble}
    last=$(ssh "$host" "ls -v $logs/rsl_rl/$run/model_*.pt | tail -1")
    dest="$ckpt_dir/$(basename "$run")"
    mkdir -p "$dest"
    scp -q "$host:$last" "$dest/"
    echo "Đã kéo $(basename "$last") về $dest" ;;
  *)
    echo "Dùng: $0 push | pull | pull-run <experiment>/<run>" >&2
    exit 1 ;;
esac
