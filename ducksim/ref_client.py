"""A tiny referee client, for checking the twin by hand.

    python3 ref_client.py status
    python3 ref_client.py reset 0.0 0.0 0.0 0.6 0.0
"""

import json
import socket
import sys

HOST, PORT = "127.0.0.1", 7990


def ask(request, host=HOST, port=PORT, timeout=5.0):
    sock = socket.create_connection((host, port), timeout=timeout)
    stream = sock.makefile("rw")
    stream.write(json.dumps(request) + "\n")
    stream.flush()
    answer = json.loads(stream.readline())
    sock.close()
    return answer


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] == "status":
        print(json.dumps(ask({"op": "status"}), indent=1))
    elif sys.argv[1] == "reset":
        duck = [float(v) for v in sys.argv[2:5]] or [0.0, 0.0, 0.0]
        ball = [float(v) for v in sys.argv[5:7]] or [0.0, 0.0]
        print(json.dumps(ask({"op": "reset", "duck": duck, "ball": ball}), indent=1))
    else:
        raise SystemExit(__doc__)
