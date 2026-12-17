#!/usr/bin/env bash
# Trận 1 đấu 1 giữa hai não bài Real (microduck_course/match.py), chạy nền trong container → xem ở http://<máy>:8097/
#   ./match.sh <policy.npz vịt A trong logs/> <policy.npz vịt B trong logs/> [--speed 1] [--seconds 0]
# Bản RTX (nhà kho mẫu NVIDIA, camera truyền hình OVRTX → http://<máy>:8098/):
#   ./match.sh <A> <B> --task IsaacContrib-Soccer-MatchRtx-MicroDuck     (MATCH_SPP, MATCH_DOME, MATCH_TV, MATCH_ROOM_POS)
# Nhà kho "chỉ để nhìn" logs/usd_cache/warehouse_visual.usda (tạo một lần, khoảng 1 phút):
#   docker run --rm -v "$HOME/Documents/Codex/isaaclab/logs":/workspace/isaaclab/logs -v "$PWD/microduck_course":/mc:ro \
#     --entrypoint /opt/isaaclab-venv/bin/python isaac-lab-main:3.0.0 /mc/make_room_visual.py
# Lần đầu chạy bản RTX mất khoảng 7 phút khởi động (nạp nhà kho, dịch shader), sau đó chạy đúng thời gian thật.
# Xem từ ngoài mạng: cloudflared tunnel --no-autoupdate --url http://localhost:8098 (link *.trycloudflare.com tạm thời).
# Vịt A: nửa sân -x, đá vào khung vàng, não 5 hành động (RealV3h). Vịt B: nửa sân +x, đá vào khung xanh, não 4 hành
# động (RealV2). Tỉ số: docker logs -f isaac-lab-match | grep MATCH
a=${1:?policy.npz của vịt A}; b=${2:?policy.npz của vịt B}; shift 2
here=$(cd "$(dirname "$0")" && pwd)
logs="$HOME/Documents/Codex/isaaclab/logs"
script=/workspace/isaaclab/source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_course/match.py
docker rm -f isaac-lab-match >/dev/null 2>&1 || true
docker run -d --name isaac-lab-match --device nvidia.com/gpu=all --shm-size 4g -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
  -w /workspace/isaaclab -p 8097:8080 -p 8098:8081 \
  -e MATCH_SPP -e MATCH_DOME -e MATCH_TV -e MATCH_ROOM_POS -e MATCH_ROOM_USD \
  -v "$logs":/workspace/isaaclab/logs \
  -v "$here/microduck_course":/workspace/isaaclab/source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_course:ro \
  --entrypoint /opt/isaaclab-venv/bin/python isaac-lab-main:3.0.0 $script \
  --brain_a "/workspace/isaaclab/logs/$a" --brain_b "/workspace/isaaclab/logs/$b" --viz viser "$@"
