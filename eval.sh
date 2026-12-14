#!/usr/bin/env bash
# Bộ đánh giá chuẩn (microduck_course/eval_soccer.py), chạy nền trong container isaac-lab-eval; mỗi lần chỉ một lượt đánh giá.
#   ./eval.sh --name dribble5999_120s --task IsaacContrib-Soccer-Dribble-MicroDuck \
#       --checkpoint /workspace/isaaclab/logs/rsl_rl/microduck_soccer_drill/<run>/model_5999.pt --episode_s 120
#   ./eval.sh --name chase_120s --policy chase --episode_s 120
# Theo dõi: docker logs -f isaac-lab-eval | grep EVAL. Kết quả: isaaclab/logs/eval/<name>.json (kéo về bằng host_sync.sh pull).
here=$(cd "$(dirname "$0")" && pwd)
logs="$HOME/Documents/Codex/isaaclab/logs"
docker rm -f isaac-lab-eval >/dev/null 2>&1 || true
docker run -d --name isaac-lab-eval --device nvidia.com/gpu=all --shm-size 8g \
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e REAL_CAM_HFOV -e EVAL_COMMIT="$(cat "$here/SYNCED_FROM" 2>/dev/null || echo unknown)" \
  -w /workspace/isaaclab -v "$logs":/workspace/isaaclab/logs \
  -v "$here/microduck_course":/workspace/isaaclab/source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_course:ro \
  -v "$HOME/Documents/Codex/simready":/simready:ro -v "$HOME/Documents/Codex/simready_static":/simready_static:ro \
  --entrypoint /opt/isaaclab-venv/bin/python isaac-lab-main:3.0.0 \
  /workspace/isaaclab/source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_course/eval_soccer.py "$@"
