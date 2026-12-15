"""Nối tới robotd và mediad: JSON-RPC 2.0 trên Unix stream socket, mỗi dòng một thông điệp.

Hai đường:
  - RobotLink(path): robot.subscribe → chuỗi robot.state; robot.move / robot.head là thông báo
    (không id); robot.do là yêu cầu có id, câu trả lời (accepted / refused + lý do) được luồng
    đọc ghi lại và lấy qua last_do_result().
  - MediaLink(path): media.ball → chuỗi media.ballSeen (mỗi cái kèm giờ nhận); media.frame là
    giao thức một lần: hello, yêu cầu, một dòng JSON MediaFrameHeader, rồi đúng `bytes` byte thô.

Nguồn: duck-ipc-proto/src/lib.rs (method::HELLO L956, HelloParams L3063-3072, API_VERSION L775,
BallDetectParams L3751-3791, MediaFrameHeader L5019-5051, SubscribeParams L4704-4714);
mediad/src/snapshot.rs L8-51 (hello rồi media.frame rồi bytes); mediad/src/frame.rs L247-380
(sau khi trả khung thì đóng kết nối).
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time

import numpy as np

API_VERSION = 77  # duck-ipc-proto/src/lib.rs L775
CLIENT_NAME = "intent"

ROBOT_SOCK = "/run/robotd.sock"  # socket::ROBOT
MEDIA_SOCK = "/run/mediad/media.sock"  # socket::MEDIA
SIM_ROBOT_SOCK = "~/.cache/duck-sim/duck.sock"  # scripts/duck-sim: duck.sock → duck-a.sock
SIM_MEDIA_SOCK = "~/.cache/duck-sim/duck-a-frame.sock"  # scripts/duck-sim: --frame-socket $STATE/duck-a-frame.sock

# BallDetectParams::default (duck-ipc-proto/src/lib.rs L3778-3791)
BALL_PARAMS = {
    "u_min": 145,
    "v_min": 134,
    "y_min": 20,
    "min_cells": 6,
    "min_fill": 0.45,
    "max_aspect": 1.8,
    "search_hz": 5.0,
    "track_hz": 15.0,
}


def _have_unix() -> bool:
    return hasattr(socket, "AF_UNIX")


def _connect(path: str):
    """Mở một Unix stream socket; trả None khi máy không có AF_UNIX hoặc không kết nối được."""
    if not _have_unix():
        return None
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5.0)
    s.connect(os.path.expanduser(path))
    return s


class _Line:
    """Đọc / ghi từng dòng JSON có khoá riêng; mọi lỗi được nuốt và ghi vào `error`."""

    def __init__(self, sock):
        self.sock = sock
        self.lock = threading.Lock()
        self.error = None
        self.buf = b""

    def send(self, obj: dict) -> bool:
        line = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        with self.lock:
            try:
                self.sock.sendall(line)
                return True
            except OSError as e:  # noqa: PERF203
                self.error = f"ghi: {e}"
                return False

    def read_line(self):
        """Một dòng (không có '\\n') hoặc None khi đóng / lỗi."""
        while b"\n" not in self.buf:
            try:
                chunk = self.sock.recv(65536)
            except socket.timeout:
                return None
            except OSError as e:
                self.error = f"đọc: {e}"
                return None
            if not chunk:
                return None
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line

    def read_exact(self, n: int):
        """Đúng n byte thô."""
        while len(self.buf) < n:
            try:
                chunk = self.sock.recv(min(1 << 20, n - len(self.buf)))
            except OSError as e:
                self.error = f"đọc: {e}"
                return None
            if not chunk:
                return None
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def _hello_request(client: str | None = CLIENT_NAME) -> dict:
    """hello: duck-ipc-proto HelloParams {api_version, client?}. mediad và robotd đều trả lời."""
    params = {"api_version": API_VERSION}
    if client is not None:
        params["client"] = client
    return {"jsonrpc": "2.0", "id": 1, "method": "hello", "params": params}


class RobotLink:
    """Một kết nối tới robotd: trạng thái mới nhất + số thứ tự, lệnh vận tốc / đầu, kỹ năng."""

    def __init__(self, path: str = ROBOT_SOCK):
        self.path = path
        self.sock = _connect(path)
        if self.sock is None:
            raise OSError(f"không kết nối được {path} (AF_UNIX: {_have_unix()})")
        self.line = _Line(self.sock)
        self.cond = threading.Condition()
        self.state = None  # dict robot.state mới nhất
        self.seq = 0  # tăng mỗi robot.state mới
        self.hello = None
        self.subscribe_result = None
        self.errors = []  # mọi lỗi và lời từ chối, không bao giờ ném trong luồng đọc
        self.do_results = []  # [(skill, accepted, reason)]
        self._do_id = 100
        self._pending_do = {}
        self._stop = False
        self.reader = None

    # --- giao tiếp ---

    def _request(self, method: str, params, req_id: int):
        return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}

    def hello_first(self, client: str = CLIENT_NAME):
        """Gửi hello (HelloParams: api_version + client) và đọc câu trả lời. robotd dùng `client`
        cho MoveState.source; mediad cũng yêu cầu hello trước media.frame."""
        if self.hello is not None:
            return self.hello
        self.line.send(_hello_request(client))
        raw = self.line.read_line()
        if raw is None:
            self.errors.append("hello: không có trả lời")
            return None
        try:
            msg = json.loads(raw)
        except ValueError as e:
            self.errors.append(f"hello: {e}")
            return None
        if "error" in msg:
            self.errors.append(f"hello: {msg['error']}")
            return None
        self.hello = msg.get("result")
        return self.hello

    def subscribe(self, hz: int = 50):
        """robot.subscribe {hz} rồi chạy luồng đọc giữ robot.state mới nhất."""
        self.hello_first()
        self.line.send(self._request("robot.subscribe", {"hz": int(hz)}, 2))
        self.reader = threading.Thread(target=self._read, name="robot-link", daemon=True)
        self.reader.start()
        return self

    def _read(self):
        while not self._stop:
            raw = self.line.read_line()
            if raw is None:
                if self.line.error:
                    self.errors.append(self.line.error)
                return
            try:
                msg = json.loads(raw)
            except ValueError as e:
                self.errors.append(f"JSON: {e}")
                continue
            if msg.get("method") == "robot.state":
                params = msg.get("params")
                if isinstance(params, dict):
                    with self.cond:
                        self.state = params
                        self.seq += 1
                        self.cond.notify_all()
                continue
            if "id" not in msg:
                continue
            if msg.get("id") == 2 and "result" in msg:
                self.subscribe_result = msg["result"]
                if isinstance(msg["result"], dict) and not msg["result"].get("accepted", True):
                    self.errors.append(f"robot.subscribe từ chối: {msg['result']}")
                continue
            if "error" in msg:
                self.errors.append(f"robotd: {msg['error']}")
                self._finish_do(msg.get("id"), False, str(msg["error"].get("message", "")))
                continue
            result = msg.get("result")
            if isinstance(result, dict) and "accepted" in result:
                self._finish_do(msg.get("id"), bool(result["accepted"]), result.get("reason"))

    def _finish_do(self, req_id, accepted, reason):
        skill = self._pending_do.pop(req_id, None)
        if skill is None:
            return
        with self.cond:
            self.do_results.append((skill, accepted, reason))
            if not accepted:
                self.errors.append(f"robot.do {skill} từ chối: {reason}")
            self.cond.notify_all()

    def wait_state(self, timeout: float = 1.0, seen: int = -1):
        """Chờ robot.state MỚI hơn `seen` (mặc định: hơn cái vừa nhận). Trả (state, seq) hoặc None."""
        with self.cond:
            want = self.seq if seen < 0 else seen
            if self.seq > want:
                return self.state, self.seq
            ok = self.cond.wait_for(lambda: self.seq > want, timeout)
            return (self.state, self.seq) if ok else None

    def state_now(self):
        with self.cond:
            return self.state, self.seq

    def move(self, vx: float, vy: float, vyaw: float):
        """robot.move — ý định liên tục, gửi làm thông báo (không id)."""
        return self.line.send(
            {"jsonrpc": "2.0", "method": "robot.move", "params": {"vx": float(vx), "vy": float(vy), "vyaw": float(vyaw)}}
        )

    def head(self, neck_pitch, head_pitch, head_yaw, head_roll, alpha: float = 1.0):
        """robot.head — radian, thứ tự [neck_pitch, head_pitch, head_yaw, head_roll]; alpha là
        tốc độ trượt mỗi nhịp (0..1), chỉ áp dụng cho lần gửi này."""
        return self.line.send(
            {
                "jsonrpc": "2.0",
                "method": "robot.head",
                "params": {
                    "neck_pitch": float(neck_pitch),
                    "head_pitch": float(head_pitch),
                    "head_yaw": float(head_yaw),
                    "head_roll": float(head_roll),
                    "alpha": float(alpha),
                },
            }
        )

    def do(self, skill: str):
        """robot.do {skill} — yêu cầu có id; câu trả lời (accepted / refused + lý do) do luồng đọc
        ghi lại, lấy qua last_do_result()."""
        with self.cond:
            self._do_id += 1
            req_id = self._do_id
            self._pending_do[req_id] = skill
        ok = self.line.send(self._request("robot.do", {"skill": str(skill)}, req_id))
        if not ok:
            self._finish_do(req_id, False, "không gửi được")
        return req_id

    def last_do_result(self, timeout: float = 0.5):
        """(skill, accepted, reason) của robot.do gần nhất đã có trả lời, hoặc None."""
        with self.cond:
            if not self.do_results:
                self.cond.wait_for(lambda: bool(self.do_results), timeout)
            return self.do_results[-1] if self.do_results else None

    def close(self):
        self._stop = True
        self.line.close()


class MediaLink:
    """Hai kết nối tới mediad: một cho media.ball (luồng đọc), một cho media.frame (một lần)."""

    def __init__(self, path: str = MEDIA_SOCK):
        self.path = path
        self.cond = threading.Condition()
        self.balls = []  # [(seq, at, params)] — giữ MỌI media.ballSeen
        self.ball_seq = 0
        self.errors = []
        self.hello = None
        self._ball_line = None
        self._frame_line = None
        self._frame_id = 1
        self._stop = False
        self.reader = None
        self.intrinsics_value = None

    # --- media.ball ---

    def subscribe_ball(self, **params):
        """media.ball trên kết nối riêng; luồng đọc giữ mọi media.ballSeen kèm giờ nhận."""
        sock = _connect(self.path)
        if sock is None:
            raise OSError(f"không kết nối được {self.path}")
        self._ball_line = _Line(sock)
        p = dict(BALL_PARAMS)
        p.update(params)
        self._ball_line.send({"jsonrpc": "2.0", "id": 1, "method": "media.ball", "params": p})
        self.reader = threading.Thread(target=self._read_ball, name="media-ball", daemon=True)
        self.reader.start()
        return self

    def _read_ball(self):
        answered = False
        while not self._stop:
            raw = self._ball_line.read_line()
            if raw is None:
                if self._ball_line.error:
                    self.errors.append(self._ball_line.error)
                return
            try:
                msg = json.loads(raw)
            except ValueError as e:
                self.errors.append(f"JSON: {e}")
                continue
            if msg.get("method") == "media.ballSeen":
                params = msg.get("params")
                if isinstance(params, dict):
                    with self.cond:
                        self.ball_seq += 1
                        self.balls.append((self.ball_seq, time.monotonic(), params))
                        del self.balls[:-200]  # chỉ giữ tin gần đây: client đọc theo seq mỗi nhịp
                        self.cond.notify_all()
                continue
            if not answered:
                answered = True
                if "error" in msg:
                    self.errors.append(f"media.ball: {msg['error']}")
                continue
            if "error" in msg:
                self.errors.append(f"mediad: {msg['error']}")

    def ball_since(self, seq: int):
        """Mọi media.ballSeen có số thứ tự > seq: [(seq, at, params)]."""
        with self.cond:
            return [b for b in self.balls if b[0] > seq]

    # --- media.frame ---

    def _frame_connect(self):
        """Mở kết nối khung hình và gửi hello (mediad/src/snapshot.rs L17-30)."""
        sock = _connect(self.path)
        if sock is None:
            raise OSError(f"không kết nối được {self.path}")
        line = _Line(sock)
        line.send(_hello_request(None))
        raw = line.read_line()
        if raw is None:
            line.close()
            raise OSError("hello: không có trả lời")
        msg = json.loads(raw)
        if "error" in msg:
            line.close()
            raise OSError(f"hello: {msg['error']}")
        self.hello = msg.get("result")
        self._frame_line = line

    def frame(self):
        """Một khung: (header dict, mảng uint8 UYVY). Dùng lại kết nối khi còn mở; mở lại khi
        mediad đóng (mediad/src/frame.rs L375: trả khung xong là đóng)."""
        for attempt in (0, 1):
            if self._frame_line is None:
                self._frame_connect()
            line = self._frame_line
            self._frame_id += 1
            req_id = self._frame_id
            line.send({"jsonrpc": "2.0", "id": req_id, "method": "media.frame", "params": None})
            raw = line.read_line()
            if raw is None:
                line.close()
                self._frame_line = None
                if attempt == 0:
                    continue
                raise OSError(line.error or "media.frame: không có trả lời")
            msg = json.loads(raw)
            if "error" in msg:
                raise OSError(f"media.frame: {msg['error']}")
            header = msg.get("result")
            if not isinstance(header, dict) or "bytes" not in header:
                raise OSError(f"media.frame: trả lời không phải MediaFrameHeader: {msg}")
            data = line.read_exact(int(header["bytes"]))
            if data is None:
                line.close()
                self._frame_line = None
                raise OSError(line.error or "media.frame: thiếu byte của khung")
            # mediad đóng kết nối sau khung; lần sau sẽ mở lại.
            line.close()
            self._frame_line = None
            return header, np.frombuffer(bytes(data), dtype=np.uint8)
        raise OSError("media.frame: không lấy được khung")

    # --- nội tại ---

    def intrinsics(self, timeout: float = 1.0):
        """Nội tại camera nếu mediad công bố qua `media.video`.

        `media.video` chỉ được trả lời trên kênh điều khiển WebRTC của mediad
        (mediad/src/session.rs L247-260), KHÔNG phải trên socket cục bộ: mediad/src/frame.rs L328-338
        trả lời "is not served by mediad" cho mọi phương thức không phải hello / media.frame /
        media.laser / media.ball / media.detect. Vì vậy hàm này hỏi thử `media.video` trên socket
        cục bộ; gần như luôn bị từ chối (method not found) và khi đó trả None, để client dùng
        `Intrinsics.from_hfov` + `fit_from_ball`.
        """
        if self.intrinsics_value is not None:
            return self.intrinsics_value
        try:
            sock = _connect(self.path)
            if sock is None:
                return None
            line = _Line(sock)
            line.send(_hello_request(None))
            line.read_line()
            line.send({"jsonrpc": "2.0", "id": 2, "method": "media.video", "params": {}})
            raw = line.read_line()
            line.close()
            if raw is None:
                return None
            msg = json.loads(raw)
            params = msg.get("result") if isinstance(msg.get("result"), dict) else {}
            got = params.get("intrinsics")
            if isinstance(got, dict) and "fx" in got:
                self.intrinsics_value = got
                return got
            self.errors.append("media.video không công bố intrinsics trên socket cục bộ")
        except (OSError, ValueError) as e:
            self.errors.append(f"media.video: {e}")
        return None

    def close(self):
        self._stop = True
        for line in (self._ball_line, self._frame_line):
            if line is not None:
                line.close()
