#!/usr/bin/env bash
# Chạy một script kiểm tra của microduck_course/ trong container, chỉ in dòng kết quả, ví dụ:
#   ./check.sh check_head.py --num_envs 8
script=${1:?Thiếu tên script, ví dụ check_head.py}
shift
here=$(cd "$(dirname "$0")" && pwd)
docker run --rm --device nvidia.com/gpu=all --shm-size 8g -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e REAL_CAM_HFOV -e HEAD_MESHES -w /workspace/isaaclab \
  -v "$HOME/Documents/Codex/isaaclab/logs":/workspace/isaaclab/logs \
  -v "$here/microduck_course":/workspace/isaaclab/source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_course:ro \
  -v "$HOME/Documents/Codex/simready":/simready:ro -v "$HOME/Documents/Codex/simready_static":/simready_static:ro \
  --entrypoint /opt/isaaclab-venv/bin/python isaac-lab-main:3.0.0 \
  /workspace/isaaclab/source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_course/"$script" "$@" 2>&1 \
  | grep -E "^\[(HEAD|CAM|PERC|SENS|REAL|GAZE|EVAL|POLLEN|EXPORT|INTENT|KICK)\]|Traceback|Error" -A3
