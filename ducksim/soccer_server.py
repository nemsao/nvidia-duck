"""A soccer pitch in Pollen's digital twin — the Isaac Lab "Real" task, in MuJoCo.

`scripts/duck-sim-soccer` starts this instead of `mjlab_microduck.sim.body_server`; everything
else (the JSON protocol on 7801, the 50 Hz loop, the head camera and its frame port, the daemons)
is body_server's own code, imported and reused rather than copied.

What this file adds on top of it:

* **The pitch.** `build_world` is replaced by one that starts from the same `backlash` scene,
  builds it with `mujoco.MjSpec` and adds the field of `microduck_course/soccer_env_cfg.py`
  (`field_layout`, with the Real task's colours from `real_env_cfg.py`: yellow posts at +x, blue
  posts at -x, a white crossbar) and the ball of `drill_env_cfg.py` (`BALL_COLOR`, the 70 mm /
  15 g ball of `soccer_team.py`).
* **A referee.** A thread with a tiny JSON-lines TCP server on 127.0.0.1:7990 that reads the
  world under body_server's own lock and raises `scored` / `own_goal` / `out`. Like the Isaac Lab
  Real task there is no throw-in: `out` is only counted (eval_soccer.py's "ball out" metric), the
  ball stays between the line and the boards and play goes on.

    {"op": "status"}
    {"op": "reset", "duck": [x, y, yaw], "ball": [x, y]}

Every command-line argument is body_server's, because `duck-sim` passes them:
`--port --ducks --keyframe --headless --scene --cameras --frame-port --camera-fps`. The only
extra one is `--label`, which exists so that `duck-sim down` — which looks for the string
`body_server --port <port>` in the process's command line before signalling it — still finds
this process.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import socketserver
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from mjlab_microduck.sim import body_server as bs

# ── the field, as `soccer_env_cfg.field_layout` writes it ──────────────────────

FIELD_X, FIELD_Y = 1.5, 1.0  # half length, half width
GOAL_HALF_W, GOAL_H, GOAL_DEPTH = 0.3, 0.25, 0.22
LINE_W = 0.02
BOARD_GAP = 0.15  # the boards sit this far outside the lines
WALL_H, WALL_T = 0.06, 0.03
POST = 0.025
Z_LINE = 0.0015

GRASS = (0.13, 0.45, 0.16)
WHITE = (0.95, 0.95, 0.95)
BOARD = (0.85, 0.85, 0.80)
# `real_env_cfg.MicroDuckSoccerRealEnvCfg`: yellow for the goal the duck attacks, blue for its
# own, and a white crossbar so the head camera can tell the two posts apart.
YELLOW = (1.0, 0.85, 0.05)
BLUE = (0.10, 0.35, 0.95)

# ── the ball, as `drill_env_cfg` / `soccer_team` write it ──────────────────────

BALL_R, BALL_MASS = 0.035, 0.015  # the Pollen ball the kick policies were trained on
BALL_COLOR = (1.0, 0.1, 0.8)  # magenta: no grass, line, post or duck is this colour
BALL_INERTIA = 1.225e-5  # (2/3) m r², a hollow sphere — the ball.xml of microduck_rl
# `real_env_cfg` randomises the ball's material over these ranges at startup; the twin takes the
# middle of each, because a twin that changed its ball every episode would not be reproducible.
BALL_FRICTION = 0.55  # static/dynamic 0.3 .. 0.8
BALL_TORSIONAL, BALL_ROLLING = 0.005, 0.002  # so it rolls, and then stops
BALL_RESTITUTION_SOLREF = (0.03, 1.0)  # a slightly soft contact, restitution ~0.15

# ── the rules, as `soccer_score_env_cfg` / `soccer_team` write them ────────────

GOAL_LINE = FIELD_X + 0.03  # the ball's centre has to be 3 cm past the line
EPISODE_S = 120.0  # `MicroDuckSoccerRealEnvCfg.episode_length_s`
THROW_INSET = 0.3  # `TeamRulesCfg.throw_inset`
THROW_MAX_DIST = 0.6  # `TeamRulesCfg.throw_max_dist`
THROW_ROLL_SPEED = 0.25  # `TeamRulesCfg.throw_roll_speed`

REF_HOST, REF_PORT = "127.0.0.1", 7990


def _name(name: str) -> str:
    """MuJoCo has no `+` or `-` in a name; the Isaac Lab helper renames them the same way."""
    return name.replace("+", "p").replace("-", "m")


def _box(spec: mujoco.MjSpec, name, center, size, color, collide: bool, yaw_deg: float = 0.0) -> None:
    """One box of `field_layout` — `size` is the full size there, MuJoCo wants half extents."""
    geom = spec.worldbody.add_geom(
        name=_name(name),
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[size[0] / 2.0, size[1] / 2.0, size[2] / 2.0],
        pos=list(center),
    )
    geom.rgba = [color[0], color[1], color[2], 1.0]
    if not collide:
        geom.contype = 0
        geom.conaffinity = 0
    if yaw_deg:
        half = math.radians(yaw_deg) / 2.0
        geom.quat = [math.cos(half), 0.0, 0.0, math.sin(half)]


def add_field(spec: mujoco.MjSpec, visuals: bool = True) -> None:
    """The pitch of `soccer_env_cfg.field_layout` (Real colours), one geom per USD prim."""
    if visuals:
        margin = max(0.3, BOARD_GAP + 0.15)
        _box(spec, "grass", (0.0, 0.0, 0.0005), (2 * (FIELD_X + margin), 2 * (FIELD_Y + margin), 0.001), GRASS, False)
        for s in (-1, 1):
            _box(spec, f"touch_{s:+d}", (0.0, s * FIELD_Y, Z_LINE), (2 * FIELD_X, LINE_W, 0.001), WHITE, False)
            _box(spec, f"goalline_{s:+d}", (s * FIELD_X, 0.0, Z_LINE), (LINE_W, 2 * FIELD_Y, 0.001), WHITE, False)
            # The penalty area, 0.35 x 1.0 m.
            _box(spec, f"area_front_{s:+d}", (s * (FIELD_X - 0.35), 0.0, Z_LINE), (LINE_W, 1.0, 0.001), WHITE, False)
            for t in (-1, 1):
                _box(
                    spec,
                    f"area_side_{s:+d}{t:+d}",
                    (s * (FIELD_X - 0.175), t * 0.5, Z_LINE),
                    (0.35, LINE_W, 0.001),
                    WHITE,
                    False,
                )
        _box(spec, "halfway", (0.0, 0.0, Z_LINE), (LINE_W, 2 * FIELD_Y, 0.001), WHITE, False)
        # The centre circle, radius 0.3 m, from 32 segments.
        r, k = 0.3, 32
        for i in range(k):
            a = 2 * math.pi * (i + 0.5) / k
            _box(
                spec,
                f"circle_{i}",
                (r * math.cos(a), r * math.sin(a), Z_LINE),
                (2 * math.pi * r / k + 0.004, LINE_W, 0.001),
                WHITE,
                False,
                math.degrees(a) + 90,
            )

    # The boards, 6 cm high, leaving the goal mouths open.
    for s in (-1, 1):
        _box(
            spec,
            f"board_long_{s:+d}",
            (0.0, s * (FIELD_Y + BOARD_GAP), WALL_H / 2),
            (2 * (FIELD_X + BOARD_GAP) + WALL_T, WALL_T, WALL_H),
            BOARD,
            True,
        )
        side_len = FIELD_Y + BOARD_GAP - GOAL_HALF_W
        for t in (-1, 1):
            cy = t * (GOAL_HALF_W + side_len / 2)
            _box(
                spec,
                f"board_end_{s:+d}{t:+d}",
                (s * (FIELD_X + BOARD_GAP), cy, WALL_H / 2),
                (WALL_T, side_len, WALL_H),
                BOARD,
                True,
            )

    # The goals: two posts, a crossbar, a net behind and at the sides.
    for s in (-1, 1):
        color = YELLOW if s > 0 else BLUE
        gx = s * FIELD_X
        for t in (-1, 1):
            _box(spec, f"post_{s:+d}{t:+d}", (gx, t * GOAL_HALF_W, GOAL_H / 2), (POST, POST, GOAL_H), color, True)
            _box(
                spec,
                f"net_side_{s:+d}{t:+d}",
                (gx + s * GOAL_DEPTH / 2, t * GOAL_HALF_W, GOAL_H / 2),
                (GOAL_DEPTH, 0.006, GOAL_H),
                WHITE,
                True,
            )
        _box(spec, f"bar_{s:+d}", (gx, 0.0, GOAL_H), (POST, 2 * GOAL_HALF_W + POST, POST), WHITE, True)
        _box(
            spec,
            f"net_back_{s:+d}",
            (gx + s * GOAL_DEPTH, 0.0, GOAL_H / 2),
            (0.006, 2 * GOAL_HALF_W, GOAL_H),
            WHITE,
            True,
        )
        _box(
            spec,
            f"net_top_{s:+d}",
            (gx + s * GOAL_DEPTH / 2, 0.0, GOAL_H),
            (GOAL_DEPTH, 2 * GOAL_HALF_W, 0.004),
            WHITE,
            False,
        )


def add_ball(spec: mujoco.MjSpec, pos=(0.35, 0.0)) -> None:
    """The ball: a free sphere, `BALL_R` / `BALL_MASS` from the task config."""
    body = spec.worldbody.add_body(name="ball", pos=[pos[0], pos[1], BALL_R + 0.005])
    body.add_freejoint(name="ball_freejoint")
    # An explicit inertial, so the ball is a hollow shell like `microduck_rl`'s ball.xml and the
    # one the kick policies were trained on, and not the solid sphere MuJoCo would infer.
    body.mass = BALL_MASS
    body.ipos = [0.0, 0.0, 0.0]
    body.inertia = [BALL_INERTIA, BALL_INERTIA, BALL_INERTIA]
    geom = body.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0.0, 0.0])
    geom.rgba = [BALL_COLOR[0], BALL_COLOR[1], BALL_COLOR[2], 1.0]
    geom.condim = 6  # with the rolling friction below: it rolls, and then it stops
    geom.friction = [BALL_FRICTION, BALL_TORSIONAL, BALL_ROLLING]
    geom.solref = list(BALL_RESTITUTION_SOLREF)


def soccer_build_world(scene: Path, count: int) -> mujoco.MjModel:
    """`body_server.build_world`, plus the pitch and the ball.

    The scene already holds one duck; further ducks are attached the way body_server does it, so
    `--ducks` still means what it means there. The pitch is added once, in world coordinates.
    """
    spec = mujoco.MjSpec.from_file(str(scene))
    add_field(spec)
    add_ball(spec)
    for index in range(1, count):
        robot = mujoco.MjSpec.from_file(str(bs.ROBOT_ONLY))
        frame = spec.worldbody.add_frame(pos=[0.0, index * bs.SPACING, 0.0])
        spec.attach(robot, prefix=bs.duck_prefix(index), frame=frame)
    return spec.compile()


# ── the referee ────────────────────────────────────────────────────────────────


class Referee:
    """The rules, in a thread: reads the world under body_server's lock and answers on TCP."""

    def __init__(self, world: "SoccerWorld", host: str = REF_HOST, port: int = REF_PORT):
        self.world = world
        self.host, self.port = host, port
        self.model = world.model
        self.ball_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_freejoint")
        if self.ball_joint < 0:
            raise SystemExit("the model has no ball_freejoint")
        self.ball_qpos = int(self.model.jnt_qposadr[self.ball_joint])
        self.ball_dof = int(self.model.jnt_dofadr[self.ball_joint])
        self.body = None  # duck 0, once body_server has built it
        self.lock = threading.Lock()
        self.events: list[dict] = []
        self.counts = {"scored": 0, "own_goal": 0, "out": 0, "time_out": 0}
        self.episode_start = 0.0
        self.random = random.Random(20261215)
        self.in_flight = False

    # ── reading ────────────────────────────────────────────────────────────

    def _ball(self) -> tuple[list[float], list[float]]:
        data = self.world.data
        pos = [float(v) for v in data.qpos[self.ball_qpos : self.ball_qpos + 3]]
        vel = [float(v) for v in data.qvel[self.ball_dof : self.ball_dof + 3]]
        return pos, vel

    def _duck(self) -> tuple[list[float], float, float]:
        """Trunk [x, y, z], yaw and tilt in degrees."""
        body = self.body
        data = self.world.data
        pos = [float(v) for v in data.qpos[body.trunk : body.trunk + 3]]
        w, x, y, z = (float(v) for v in data.qpos[body.trunk + 3 : body.trunk + 7])
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        # The trunk's own up axis against the world's: 0 is upright, 90 is lying down.
        up_z = 1.0 - 2.0 * (x * x + y * y)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, up_z))))
        return pos, yaw, tilt

    def _lowest_point(self) -> float:
        """The lowest point of the duck's collision geometry, in world z."""
        data, model = self.world.data, self.model
        lowest = float("inf")
        for geom in range(model.ngeom):
            if model.geom_contype[geom] == 0:
                continue
            body = model.geom_bodyid[geom]
            # Only the duck: the floor, the boards, the posts and the ball are not the duck.
            if body == 0 or mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) == "ball":
                continue
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[geom]
                adr, num = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                verts = model.mesh_vert[adr : adr + num]
                rotation = data.geom_xmat[geom].reshape(3, 3)
                world = (rotation @ verts.T).T + data.geom_xpos[geom]
                lowest = min(lowest, float(world[:, 2].min()))
            else:
                lowest = min(lowest, float(data.geom_xpos[geom][2] - model.geom_rbound[geom]))
        return lowest

    # ── writing ────────────────────────────────────────────────────────────

    def _place_ball(self, x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> None:
        data = self.world.data
        data.qpos[self.ball_qpos : self.ball_qpos + 3] = [x, y, BALL_R + 0.005]
        data.qpos[self.ball_qpos + 3 : self.ball_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[self.ball_dof : self.ball_dof + 6] = 0.0
        data.qvel[self.ball_dof] = vx
        data.qvel[self.ball_dof + 1] = vy

    def _reset_episode(self) -> None:
        """The Isaac Lab task ends the episode; the referee starts the next one where it does."""
        self._place_ball(0.0, 0.0)
        self.episode_start = float(self.world.data.time)
        self.in_flight = False

    def _throw_in(self, ball: list[float]) -> None:
        """`TeamVecEnv._throw`: an invisible person puts the ball back in play.

        With `throw_roll_speed > 0` the ball is set down just inside the lines and rolled towards
        a random point in the pitch, at most `throw_max_dist` from where it went out.
        """
        lim = (FIELD_X - THROW_INSET, FIELD_Y - THROW_INSET)
        target = [self.random.uniform(-lim[0], lim[0]), self.random.uniform(-lim[1], lim[1])]
        entry = [max(-lim[0], min(lim[0], ball[0])), max(-lim[1], min(lim[1], ball[1]))]
        target = [
            entry[0] + max(-THROW_MAX_DIST, min(THROW_MAX_DIST, target[0] - entry[0])),
            entry[1] + max(-THROW_MAX_DIST, min(THROW_MAX_DIST, target[1] - entry[1])),
        ]
        edge = (FIELD_X - 0.05, FIELD_Y - 0.05)
        start = [max(-edge[0], min(edge[0], ball[0])), max(-edge[1], min(edge[1], ball[1]))]
        d = (target[0] - start[0], target[1] - start[1])
        norm = math.hypot(*d) or 1.0
        self._place_ball(start[0], start[1], d[0] / norm * THROW_ROLL_SPEED, d[1] / norm * THROW_ROLL_SPEED)

    def _record(self, name: str, extra: dict | None = None) -> None:
        event = {"event": name, "t": round(float(self.world.data.time), 3)}
        if extra:
            event.update(extra)
        self.events.append(event)
        del self.events[:-32]
        self.counts[name] = self.counts.get(name, 0) + 1
        print(f"== referee: {event}", flush=True)

    # ── the rules, once per pass ───────────────────────────────────────────

    def _judge(self) -> None:
        with self.world.lock:
            if self.body is None:
                return
            data = self.world.data
            ball, _ = self._ball()
            bx, by = ball[0], ball[1]
            in_mouth = abs(by) < GOAL_HALF_W
            scored = in_mouth and bx > GOAL_LINE
            own_goal = in_mouth and bx < -GOAL_LINE
            out = (abs(by) > FIELD_Y + BALL_R) or ((abs(bx) > FIELD_X + BALL_R) and not in_mouth)
            elapsed = float(data.time) - self.episode_start

            if scored or own_goal:
                self._record("scored" if scored else "own_goal", {"ball": [round(bx, 3), round(by, 3)]})
                self._reset_episode()
            elif out and not self.in_flight:
                self._record("out", {"ball": [round(bx, 3), round(by, 3)]})
                self.in_flight = True  # counted once, until the ball is back in the field
            elif not out:
                self.in_flight = False

            if elapsed >= EPISODE_S:
                self._record("time_out", {"episode_s": round(elapsed, 2)})
                self._reset_episode()

    def status(self) -> dict:
        with self.world.lock:
            ball, ball_vel = self._ball()
            now = float(self.world.data.time)
            episode = now - self.episode_start
            if self.body is None:
                duck, yaw, tilt = [0.0, 0.0, 0.0], 0.0, 0.0
            else:
                duck, yaw, tilt = self._duck()
        with self.lock:
            events = list(self.events[-8:])
            counts = dict(self.counts)
        return {
            "ok": True,
            "time": round(now, 4),
            "episode_time": round(episode, 3),
            "episode_length_s": EPISODE_S,
            "ball": [round(v, 4) for v in ball],
            "ball_vel": [round(v, 4) for v in ball_vel],
            "duck": [round(duck[0], 4), round(duck[1], 4), round(duck[2], 4), round(yaw, 4)],
            "tilt": round(tilt, 2),
            "events": events,
            "counts": counts,
        }

    def reset(self, request: dict) -> dict:
        """Teleport the duck and the ball. With `"stand": true` the duck is first put in body_server's home pose,
        upright (what an Isaac Lab reset starts from, and the way out of a fall robotd gave up on); otherwise its
        joint angles are kept."""
        duck = request.get("duck") or [0.0, 0.0, 0.0]
        ball = request.get("ball") or [0.0, 0.0]
        x, y, yaw = float(duck[0]), float(duck[1]), float(duck[2])
        bx, by = float(ball[0]), float(ball[1])
        body = self.body
        with self.world.lock:
            data, model = self.world.data, self.model
            if request.get("stand"):
                body.place(None, 0.125, 0.0)  # home pose, trunk 0.125 m, upright (body_server --keyframe help)
            # The duck's free joint: keep every joint angle, zero every velocity.
            data.qpos[body.trunk + 0] = x
            data.qpos[body.trunk + 1] = y
            data.qpos[body.trunk + 3 : body.trunk + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
            data.qvel[body.trunk_dof : body.trunk_dof + 6] = 0.0
            data.qvel[body.qvel_adr] = 0.0
            # Height: drop the trunk until the feet touch the ground, whatever pose it is in.
            mujoco.mj_forward(model, data)
            data.qpos[body.trunk + 2] -= self._lowest_point() - 0.001
            data.qvel[body.trunk_dof : body.trunk_dof + 6] = 0.0
            data.qvel[body.qvel_adr] = 0.0
            self._place_ball(bx, by)
            mujoco.mj_forward(model, data)
            if not body.released:
                body.remember()
            self.episode_start = float(data.time)
            self.in_flight = False
        return self.status()

    def dispatch(self, request: dict) -> dict:
        op = request.get("op")
        if op == "status":
            return self.status()
        if op == "reset":
            return self.reset(request)
        if op == "qpos":  # the whole state, for record_episode.py to render offline
            with self.world.lock:
                return {"t": float(self.world.data.time), "qpos": [float(v) for v in self.world.data.qpos]}
        raise ValueError(f"unknown op {op!r}")

    def serve_forever(self) -> None:
        referee = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                for raw in self.rfile:
                    try:
                        answer = referee.dispatch(json.loads(raw))
                    except Exception as error:  # a bad line must not take the simulator down
                        answer = {"ok": False, "error": str(error)}
                    self.wfile.write((json.dumps(answer) + "\n").encode())
                    self.wfile.flush()

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        server = Server((self.host, self.port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"== referee: listening on {self.host}:{self.port}", flush=True)
        while True:
            try:
                self._judge()
            except Exception as error:
                print(f"== referee: {error}", flush=True)
            time.sleep(0.01)


class SoccerWorld(bs.World):
    """`body_server.World`, built by `soccer_build_world`, with the referee beside it."""

    def __init__(self, scene: Path, count: int = 1):
        self.duck_bodies = count
        super().__init__(scene, count)
        self.referee = Referee(self)
        threading.Thread(target=self._referee_thread, daemon=True).start()

    def _referee_thread(self) -> None:
        while not self.bodies:
            time.sleep(0.05)
        self.referee.body = self.bodies[0]
        self.referee.serve_forever()


# ── the entry point ────────────────────────────────────────────────────────────


def main() -> None:
    # `--label` is ours alone: body_server's parser must never see it. It is in the process's
    # command line all the same, which is the whole point — `duck-sim down` looks for
    # "body_server --port <port>" there before it signals anything.
    argv = sys.argv[1:]
    if "--label" in argv:
        at = argv.index("--label")
        del argv[at : at + 2]
    sys.argv = [sys.argv[0]] + argv

    bs.build_world = soccer_build_world
    bs.World = SoccerWorld
    bs.main()


if __name__ == "__main__":
    main()
