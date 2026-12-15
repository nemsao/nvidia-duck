# Sân bóng trong twin (ducksim)

Bản sao số của bài **Isaac Lab "Real"** (`microduck_course/real_env_cfg.py`) chạy trong MuJoCo của
`microduck_rl`, cộng một trọng tài. Mọi thứ nằm trong thư mục này; bản triển khai ở
`~/Documents/Codex/ducksim/soccer/` trên máy `admin@10.238.131.149` và `/opt/ducksim/soccer/` trong
container `ducksim`.

| File | Việc |
|---|---|
| `soccer_server.py` | Thay `mjlab_microduck.sim.body_server`: dựng sân + bóng bằng `MjSpec`, chạy lại server/loop của body_server, thêm trọng tài (cổng 7990) |
| `duck-sim-soccer` | Bản chép `scripts/duck-sim`, chỉ đổi **một dòng** khởi động body |
| `make_duck_sim_soccer.sh` | Sinh lại `duck-sim-soccer` từ `scripts/duck-sim` |
| `ref_client.py` | Client gọi trọng tài (`status` / `reset`) |
| `media_client.py` | Client `media.ball` / `media.frame` qua socket của mediad |
| `uyvy_to_png.py` | Đổi khung UYVY thô sang RGB/PNG |
| `frame_ball.png` | Khung `media.frame` lúc bóng ở trước mặt vịt |

## Khởi động

Trong container `ducksim`:

```sh
docker exec -it ducksim bash
cd /opt/ducksim/microduck
export DUCK_SIM_RL=/opt/ducksim/microduck_rl
export DUCK_SIM_STATE=/root/.cache/duck-sim
export DUCK_SIM_VIEWER=0
export DUCK_SIM_CAMERAS=a          # bật camera đầu + mediad
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export GST_PLUGIN_PATH=/usr/local/lib/gstreamer-1.0
scripts/duck-sim-soccer up          # dựng daemons, đứng dậy, xong
scripts/duck-sim-soccer realtime    # hệ số thời gian thực
scripts/duck-sim-soccer down
```

`scripts/duck-sim-soccer` khác `scripts/duck-sim` đúng một dòng:

```
-    $SETSID nohup "$PY_BIN" -m mjlab_microduck.sim.body_server \
+    $SETSID nohup "$PY_BIN" /opt/ducksim/soccer/soccer_server.py --label body_server \
```

`--label body_server` chỉ để `down` (nó tìm chuỗi `body_server --port <port>` trong dòng lệnh trước
khi bắn tín hiệu) vẫn dừng được; `soccer_server.py` tự lọc tham số này rồi gọi `body_server.main()`.
Mọi tham số dòng lệnh khác giữ nguyên nên `--cameras a --frame-port 7901 --camera-fps 30` chạy
được.

## Sân

Theo `soccer_env_cfg.field_layout` (hình học) và `real_env_cfg` (màu):

* nửa chiều dài `FIELD_X = 1.5`, nửa chiều rộng `FIELD_Y = 1.0`, vạch rộng 2 cm;
* khung thành rộng `2 × GOAL_HALF_W = 0.6`, cao `GOAL_H = 0.25`, sâu `0.22`, cột vuông 2,5 cm;
* thành sân cao 6 cm, dày 3 cm, nằm ngoài vạch biên 15 cm, chừa miệng khung thành;
* cột khung tấn công (+x) **vàng** `(1.0, 0.85, 0.05)`, khung nhà (−x) **xanh** `(0.10, 0.35, 0.95)`,
  xà ngang **trắng** — như `MicroDuckSoccerRealEnvCfg`;
* mặt cỏ `(0.13, 0.45, 0.16)`, vạch vôi `(0.95, 0.95, 0.95)`, thành `(0.85, 0.85, 0.80)`;
* bóng: cầu bán kính `0.035` m, khối lượng `0.015` kg (bóng Pollen trong `soccer_team.py`), quán tính
  vỏ rỗng `1.225e-5`, màu hồng tím `BALL_COLOR = (1.0, 0.1, 0.8)`, khớp tự do, ma sát trượt 0,55
  (giữa dải 0,3–0,8 của bài Real), ma sát lăn 0,002 — bóng lăn rồi tự dừng như trong Isaac Lab
  (đo: sút 1 m/s lăn ~1,2 m và dừng sau ~9 s).

Chỉ thành sân, cột, xà và lưới có va chạm; cỏ và vạch vôi chỉ để nhìn.

## Trọng tài (127.0.0.1:7990, JSON mỗi dòng)

```sh
python3 /opt/ducksim/soccer/ref_client.py status
python3 /opt/ducksim/soccer/ref_client.py reset 0.0 0.0 0.0 0.6 0.0   # vịt [x,y,yaw], bóng [x,y]
```

* `{"op":"status"}` → `time`, `episode_time`, `ball` [x,y,z], `ball_vel` [x,y,z],
  `duck` [x,y,z,yaw], `tilt` (độ), `events` (8 sự kiện cuối), `counts`.
* `{"op":"reset","duck":[x,y,yaw],"ball":[x,y]}` → dịch chuyển khớp tự do của vịt (giữ nguyên góc
  khớp, đặt cao độ sao cho bàn chân chạm đất, xoá vận tốc) và bóng, dưới khoá của thế giới.

Sự kiện, đúng luật bài Real:

* `scored` — tâm bóng vượt vạch khung tấn công (`x > FIELD_X + 0.03`) giữa hai cột;
* `own_goal` — tâm bóng vượt vạch khung nhà (`x < −FIELD_X − 0.03`) giữa hai cột;
* `out` — bóng ra ngoài sân; trọng tài tự xử lý như Isaac Lab: đặt bóng ngay trong vạch và lăn
  vào một điểm ngẫu nhiên trong sân, cách chỗ ra biên không quá 0,6 m (`throw_roll_speed = 0.25`);
* `time_out` — hết lượt 120 s (`episode_length_s`).

Sau bàn thắng / hết lượt, bóng về giữa sân và lượt mới bắt đầu.

## Camera

`DUCK_SIM_CAMERAS=a` → `soccer_server.py` bật camera đầu (MuJoCo offscreen, `MUJOCO_GL=egl`, GPU
`nvidia.com/gpu=all`), `duck-sim-soccer` tự chạy `mediad` nối vào cổng khung 7901.

* **Thời gian thực có camera: 1,00×** (đo 3 lần: 1,00 / 1,01 / 1,01).
* `media.ball` trên socket `/root/.cache/duck-sim/duck-a-frame.sock`:
  bóng đặt 0,6 m trước vịt đang đứng → `media.ballSeen` với `seen: true`, `cells` ≈ 150–250,
  `peak_yuv ≈ [124, 201, 221]`; bóng ở sau lưng → `seen: false`, `cells: 0`,
  `peak_yuv ≈ [205, 128, 128]` (xám).
* `media.frame` (một lần): hello → request → dòng JSON header → đúng `bytes` byte UYVY thô.
  Kết quả: **640 × 360, UYVY, 460 800 byte, `rotate: 90`**.
  `frame_ball.png` là khung đó đổi sang RGB (BT.601), **không xoay** — tức đúng những gì camera
  giao; `rotate: 90` là góc lắp camera, ai hiển thị thì tự xoay.

## Ảnh thấy gì

`frame_ball.png`: sân cỏ xanh với vạch vôi trắng và vòng cấm, thành sân màu xám nhạt, khung thành
vàng với xà ngang trắng ở phía +x, và quả bóng hồng tím nằm trên cỏ phía trước vịt.
