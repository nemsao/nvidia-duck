"""Ask mediad what the head camera sees, over its local socket.

    python3 media_client.py ball            # subscribe to media.ball, print every look
    python3 media_client.py frame out.png   # one media.frame, saved as a PNG

`media.ball` is a subscription: the answer to the request, then one `media.ballSeen` notification
per look until the connection closes. `media.frame` is a one-shot: hello, the request, a JSON
header line, then exactly `bytes` raw UYVY bytes.
"""

import json
import os
import socket
import struct
import sys

SOCK = os.environ.get("DUCK_SIM_STATE", "/root/.cache/duck-sim") + "/duck-a-frame.sock"


def connect(path=SOCK, timeout=10.0):
    sock = socket.socket(socket.AF_UNIX)
    sock.settimeout(timeout)
    sock.connect(path)
    return sock


def hello(stream):
    stream.write((json.dumps({"jsonrpc": "2.0", "id": 0, "method": "hello"}) + "\n").encode())
    stream.flush()
    return json.loads(stream.readline())


def ball(looks=6, params=None):
    sock = connect()
    stream = sock.makefile("rwb")
    hello(stream)
    request = {"jsonrpc": "2.0", "id": 1, "method": "media.ball"}
    if params:
        request["params"] = params
    stream.write((json.dumps(request) + "\n").encode())
    stream.flush()
    for _ in range(looks):
        line = stream.readline().decode().strip()
        if not line:
            break
        message = json.loads(line)
        seen = message.get("params", message)
        print(
            "ballSeen: seen=%s cells=%s peak_yuv=%s rejected=%s px=%s frame=%s"
            % (
                seen.get("seen"),
                seen.get("cells"),
                seen.get("peak_yuv"),
                seen.get("rejected"),
                seen.get("px"),
                seen.get("frame"),
            )
        )
    sock.close()


def frame(path):
    sock = connect()
    stream = sock.makefile("rwb")
    hello(stream)
    stream.write((json.dumps({"jsonrpc": "2.0", "id": 1, "method": "media.frame"}) + "\n").encode())
    stream.flush()
    header = json.loads(stream.readline())
    result = header.get("result", header)
    width, height, nbytes = result["width"], result["height"], result["bytes"]
    rotate = result.get("rotate")
    # The header line was read through a buffered stream, so the first bytes of the payload are
    # already in that buffer: reading the rest off the socket would lose them.
    raw = b""
    while len(raw) < nbytes:
        chunk = stream.read(nbytes - len(raw))
        if not chunk:
            break
        raw += chunk
    sock.close()
    print(
        "frame: %dx%d %s %d of %d bytes rotate=%s"
        % (width, height, result.get("format"), len(raw), nbytes, rotate)
    )
    return width, height, rotate, raw


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ball":
        ball(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif len(sys.argv) > 2 and sys.argv[1] == "frame":
        w, h, rotate, raw = frame(sys.argv[2])
        with open(sys.argv[2], "wb") as handle:
            handle.write(raw)
        print("raw UYVY written to", sys.argv[2])
    else:
        raise SystemExit(__doc__)
