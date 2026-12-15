# ducksim progress

## Status — ALL DONE
- [x] 0. Read repo cfgs (soccer_env_cfg, drill_env_cfg, real_env_cfg)
- [x] 1. Inspect remote container (body_server.py, camera.py, duck-sim script)
- [x] 2. Write soccer_server.py
- [x] 3. Write duck-sim-soccer
- [x] 4. Deploy + run
- [x] 5. Camera / GPU / mediad verification
- [x] 6. README.md

## Key facts (from repo)
- FIELD_X=1.5, FIELD_Y=1.0, GOAL_HALF_W=0.3, GOAL_H=0.25, GOAL_DEPTH=0.22
- BALL_R=0.04 (drill uses BALL_R,BALL_MASS from soccer_team: 0.035, 0.015) -- check which applies for "Real"
- BALL_COLOR=(1.0,0.1,0.8) magenta
- GRASS=(0.13,0.45,0.16), WHITE=(0.95,0.95,0.95), BOARD=(0.85,0.85,0.80)
- Real: YELLOW=(1.0,0.85,0.05) attacking +x posts, BLUE=(0.10,0.35,0.95) own goal -x, bar_color=WHITE
- boards 6cm high, 3cm thick, 15cm outside the lines
- episode 120 s
- ball mass scale 0.8-1.2, friction 0.3-0.8, restitution 0-0.3

## Step 1 DONE (inspection)
- Container ducksim (image ducksim:dev) has `--device nvidia.com/gpu=all` already, MUJOCO_GL=egl in env.
- body_server.py at /opt/ducksim/microduck_rl/src/mjlab_microduck/sim/body_server.py (584 lines).
  * World(scene, count) builds model via build_world; Body handles joints; main() parses args
    (--scene/--ducks/--host/--port/--headless/--cameras/--frame-port/--camera-fps/--limp/--keyframe),
    creates World, bodies, Servers, FrameServers, then run(world, headless).
  * To reuse: subclass/patch World to add field+ball, then call body_server.main() with argv patched.
- camera.py: Camera(model, name, width=640, height=360) uses mujoco.Renderer; FrameHandler sends
  4-byte LE length + raw UYVY; to_uyvy() converts RGB->UYVY.
- duck-sim start_body(): `$SETSID nohup "$PY_BIN" -m mjlab_microduck.sim.body_server --port ... --ducks ... --keyframe ... [--headless] [--scene ...] [--cameras a --frame-port 7901 --camera-fps 30]`
- duck-sim `down` kills body by pidfile `stop_one body "body_server --port $PORT"` -> our soccer server
  must still contain "body_server --port" in its cmdline OR we adjust duck-sim-soccer accordingly.
- mediad: media.ball subscription on $STATE/<name>-frame.sock (unix socket); JSON-RPC:
  send {"jsonrpc":"2.0","id":1,"method":"media.ball","params":{}} then read media.ballSeen notifications.
  media.frame: send hello then {"method":"media.frame"} -> JSON header line then raw UYVY bytes.
- BallDetectParams default: u_min 145, v_min 134, y_min 20, min_cells 6, min_fill 0.45, max_aspect 1.8.
- GPU: NVIDIA GB10, 20 cores. mujoco 3.10.0 in RL venv.
- Ball: drill/real use soccer_team BALL_R=0.035, BALL_MASS=0.015 (Real inherits drill).

## Step 2 DONE (soccer_server.py written + deployed)
- ducksim/soccer_server.py written, deployed to ~/Documents/Codex/ducksim/soccer/ and /opt/ducksim/soccer/
- Verified: MjSpec build gives 144 geoms; posts/bar/boards/net/ball all present with correct
  positions, half-sizes, rgba and contype (field geoms collide, lines/grass do not).
- ball: freejoint, mass 0.015, inertia 1.225e-5, r=0.035, magenta, condim 6, friction 0.55/0.005/0.0004

## Step 3 DONE (duck-sim-soccer)
- ducksim/duck-sim-soccer is a copy of scripts/duck-sim with ONE changed line:
  `"$PY_BIN" -m mjlab_microduck.sim.body_server \` -> `"$PY_BIN" /opt/ducksim/soccer/soccer_server.py --label body_server \`
  (`--label body_server --port $PORT` keeps `down`'s cmdline check `body_server --port $PORT` working)
- Also deployed to ~/Documents/Codex/ducksim/soccer/duck-sim-soccer and container /opt/ducksim/microduck/scripts/duck-sim-soccer
- ducksim/make_duck_sim_soccer.sh regenerates it from scripts/duck-sim

## Step 4 DONE (referee verified by hand, port 7899 test instance)
- status/reset work; duck teleports keeping joint angles, feet on ground (trunk z 0.0754 for SIT pose)
- scored / own_goal / out events fire correctly; out -> ball thrown back in (roll speed 0.25 m/s)
- after a goal the ball goes back to the centre and episode_time restarts

## Step 5 DONE (camera + mediad verified)
- `scripts/duck-sim-soccer up` with DUCK_SIM_CAMERAS=a: body + tofd + configd + updaterd + robotd + mediad
  all start; duck stands (trunk 0.115 m, gravity z -0.999).
- realtime factor WITH the camera on: 1.00x / 1.01x / 1.01x (three measurements).
- media.ball: ball 0.6 m in front -> seen=True, cells ~245, peak_yuv [124, 201, 221], px [89, 36].
  ball 0.6 m behind  -> seen=False, cells=0, peak_yuv [211,128,128] (grey).
- media.frame one-shot: 640x360 UYVY, 460800 bytes, rotate=90. Saved as ducksim/frame_ball.png
  (converted to RGB with BT.601, NOT rotated: the picture as the camera delivers it).
- FIXED media_client frame read: the header line came through a buffered stream, so the first
  payload bytes were already in the buffer; reading the rest off the socket lost 8049 bytes.
  Now reads the payload from the same buffered stream -> full 460800 bytes.
- ducksim/frame_ball.png = 640x360 RGB, the frame exactly as the camera delivers it (rotate=90 in
  the header is the mount angle; the pixels are not turned). Shows the magenta ball 0.6 m ahead on
  the grass, the penalty area and the yellow goal with a white crossbar.
- Ball rolling friction tuned: 0.002 (measured: a 1 m/s kick rolls ~1.2 m and stops in ~9 s on
  open grass; 0.0001 never stopped, 0.003 stopped in 4.5 s). Matches Isaac Lab's rolling ball.

## Step 6 DONE (README + final deploy)
- ducksim/README.md (Vietnamese) written, deployed to host ~/Documents/Codex/ducksim/soccer/ and
  container /opt/ducksim/soccer/
- All deliverables in ducksim/: soccer_server.py, duck-sim-soccer, frame_ball.png, README.md,
  PROGRESS.md (+ helpers ref_client.py, media_client.py, uyvy_to_png.py, make_duck_sim_soccer.sh)
- Container /opt/ducksim/soccer/ has the same set; host ~/Documents/Codex/ducksim/soccer/ too.
- Last verified run: duck-sim-soccer up (camera on) -> standing, realtime 1.00x, media.ball
  seen=true ahead / seen=false behind, media.frame 640x360 UYVY 460800 bytes rotate=90.
