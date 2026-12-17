"""Length-delimited JSON replies on the private supervisor/worker socket."""

import json
import struct


def send_reply(conn, value):
    data = json.dumps(value).encode()
    conn.sendall(struct.pack("!I", len(data)) + data)


def _read(conn, count):
    result = bytearray()
    while len(result) < count:
        part = conn.recv(count - len(result))
        if not part:
            raise ConnectionError("resident worker exited before replying")
        result.extend(part)
    return result


def read_reply(conn):
    (size,) = struct.unpack("!I", _read(conn, 4))
    if size > 65536:
        raise ValueError("invalid resident worker reply size")
    return json.loads(_read(conn, size))
