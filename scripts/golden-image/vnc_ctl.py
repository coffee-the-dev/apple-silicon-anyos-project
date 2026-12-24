#!/usr/bin/env python3
"""Minimal zero-dependency RFB 3.8 VNC client for headless macOS VM automation.

Supports:
  - Security Type 1 (None) and Security Type 2 (VNC Auth via standard DES)
  - Full-screen PNG screenshot capture (pure stdlib zlib + struct)
  - Mouse move / click / double-click
  - Key events, modifier combos (e.g. cmd+space, ctrl+c), and ASCII text typing
"""

import argparse
import socket
import struct
import sys
import time
import zlib

# --- Minimal pure-Python DES (RFC 6143 VNC Auth: 16-byte ECB encrypt) ---
_IP = [58,50,42,34,26,18,10,2,60,52,44,36,28,20,12,4,62,54,46,38,30,22,14,6,64,56,48,40,32,24,16,8,
       57,49,41,33,25,17,9,1,59,51,43,35,27,19,11,3,61,53,45,37,29,21,13,5,63,55,47,39,31,23,15,7]
_FP = [40,8,48,16,56,24,64,32,39,7,47,15,55,23,63,31,38,6,46,14,54,22,62,30,37,5,45,13,53,21,61,29,
       36,4,44,12,52,20,60,28,35,3,43,11,51,19,59,27,34,2,42,10,50,18,58,26,33,1,41,9,49,17,57,25]
_E  = [32,1,2,3,4,5,4,5,6,7,8,9,8,9,10,11,12,13,12,13,14,15,16,17,16,17,18,19,20,21,20,21,22,23,24,25,
       24,25,26,27,28,29,28,29,30,31,32,1]
_P  = [16,7,20,21,29,12,28,17,1,15,23,26,5,18,31,10,2,8,24,14,32,27,3,9,19,13,30,6,22,11,4,25]
_PC1 = [57,49,41,33,25,17,9,1,58,50,42,34,26,18,10,2,59,51,43,35,27,19,11,3,60,52,44,36,
        63,55,47,39,31,23,15,7,62,54,46,38,30,22,14,6,61,53,45,37,29,21,13,5,28,20,12,4]
_PC2 = [14,17,11,24,1,5,3,28,15,6,21,10,23,19,12,4,26,8,16,7,27,20,13,2,
        41,52,31,37,47,55,30,40,51,45,33,48,44,49,39,56,34,53,46,42,50,36,29,32]
_SHIFTS = [1,1,2,2,2,2,2,2,1,2,2,2,2,2,2,1]
_S = [
    [14,4,13,1,2,15,11,8,3,10,6,12,5,9,0,7, 0,15,7,4,14,2,13,1,10,6,12,11,9,5,3,8,
     4,1,14,8,13,6,2,11,15,12,9,7,3,10,5,0, 15,12,8,2,4,9,1,7,5,11,3,14,10,0,6,13],
    [15,1,8,14,6,11,3,4,9,7,2,13,12,0,5,10, 3,13,4,7,15,2,8,14,12,0,1,10,6,9,11,5,
     0,14,7,11,10,4,13,1,5,8,12,6,9,3,2,15, 13,8,10,1,3,15,4,2,11,6,7,12,0,5,14,9],
    [10,0,9,14,6,3,15,5,1,13,12,7,11,4,2,8, 13,7,0,9,3,4,6,10,2,8,5,14,12,11,15,1,
     13,6,4,9,8,15,3,0,11,1,2,12,5,10,14,7, 1,10,13,0,6,9,8,7,4,15,14,3,11,5,2,12],
    [7,13,14,3,0,6,9,10,1,2,8,5,11,12,4,15, 13,8,11,5,6,15,0,3,4,7,2,12,1,10,14,9,
     10,6,9,0,12,11,7,13,15,1,3,14,5,2,8,4, 3,15,0,6,10,1,13,8,9,4,5,11,12,7,2,14],
    [2,12,4,1,7,10,11,6,8,5,3,15,13,0,14,9, 14,11,2,12,4,7,13,1,5,0,15,10,3,9,8,6,
     4,2,1,11,10,13,7,8,15,9,12,5,6,3,0,14, 11,8,12,7,1,14,2,13,6,15,0,9,10,4,5,3],
    [12,1,10,15,9,2,6,8,0,13,3,4,14,7,5,11, 10,15,4,2,7,12,9,5,6,1,13,14,0,11,3,8,
     9,14,15,5,2,8,12,3,7,0,4,10,1,13,11,6, 4,3,2,12,9,5,15,10,11,14,1,7,6,0,8,13],
    [4,11,2,14,15,0,8,13,3,12,9,7,5,10,6,1, 13,0,11,7,4,9,1,10,14,3,5,12,2,15,8,6,
     1,4,11,13,12,3,7,14,10,15,6,8,0,5,9,2, 6,11,13,8,1,4,10,7,9,5,0,15,14,2,3,12],
    [13,2,8,4,6,15,11,1,10,9,3,14,5,0,12,7, 1,15,13,8,10,3,7,4,12,5,6,11,0,14,9,2,
     7,11,4,1,9,12,14,2,0,6,10,13,15,3,5,8, 2,1,14,7,4,10,8,13,15,12,9,0,3,5,6,11],
]

def _perm(val, table, width):
    out = 0
    for p in table:
        out = (out << 1) | ((val >> (width - p)) & 1)
    return out

def _des_encrypt_block(block8: bytes, key8: bytes) -> bytes:
    k = int.from_bytes(key8, "big")
    k56 = _perm(k, _PC1, 64)
    c, d = (k56 >> 28) & 0xFFFFFFF, k56 & 0xFFFFFFF
    subkeys = []
    for sh in _SHIFTS:
        c = ((c << sh) | (c >> (28 - sh))) & 0xFFFFFFF
        d = ((d << sh) | (d >> (28 - sh))) & 0xFFFFFFF
        subkeys.append(_perm((c << 28) | d, _PC2, 56))
    b = _perm(int.from_bytes(block8, "big"), _IP, 64)
    l, r = (b >> 32) & 0xFFFFFFFF, b & 0xFFFFFFFF
    for sk in subkeys:
        er = _perm(r, _E, 32) ^ sk
        sout = 0
        for i in range(8):
            chunk = (er >> (42 - 6 * i)) & 0x3F
            row = ((chunk & 0x20) >> 4) | (chunk & 1)
            col = (chunk >> 1) & 0xF
            sout = (sout << 4) | _S[i][row * 16 + col]
        l, r = r, l ^ _perm(sout, _P, 32)
    return _perm((r << 32) | l, _FP, 64).to_bytes(8, "big")

def vnc_des_response(challenge16: bytes, password: str) -> bytes:
    raw = password.encode("latin-1")[:8].ljust(8, b"\x00")
    # RFC 6143 reverses bit order in each key byte
    key = bytes(int(f"{b:08b}"[::-1], 2) for b in raw)
    return _des_encrypt_block(challenge16[:8], key) + _des_encrypt_block(challenge16[8:16], key)

# --- X11 KeySyms ---
KEYSYMS = {
    "return": 0xFF0D, "enter": 0xFF0D, "tab": 0xFF09, "esc": 0xFF1B, "escape": 0xFF1B,
    "backspace": 0xFF08, "delete": 0xFFFF, "space": 0x0020,
    "left": 0xFF51, "up": 0xFF52, "right": 0xFF53, "down": 0xFF54,
    "home": 0xFF50, "end": 0xFF57, "pageup": 0xFF55, "pagedown": 0xFF56,
    "shift": 0xFFE1, "ctrl": 0xFFE3, "control": 0xFFE3, "alt": 0xFFE9, "option": 0xFFE9,
    "cmd": 0xFFE7, "meta": 0xFFE7, "super": 0xFFEB,
    "f1": 0xFFBE, "f2": 0xFFBF, "f3": 0xFFC0, "f4": 0xFFC1, "f5": 0xFFC2, "f6": 0xFFC3,
    "f7": 0xFFC4, "f8": 0xFFC5, "f9": 0xFFC6, "f10": 0xFFC7, "f11": 0xFFC8, "f12": 0xFFC9,
}

SHIFT_CHARS = set('~!@#$%^&*()_+{}|:"<>?ABCDEFGHIJKLMNOPQRSTUVWXYZ')

def write_png(path: str, width: int, height: int, rgb: bytes) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    stride = width * 3
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        rows.extend(rgb[y * stride:(y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows), 4)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


class VNCClient:
    def __init__(self, host: str, port: int, password: str | None = None, timeout: float = 15.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self.width = 0
        self.height = 0
        self._handshake(password)

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise EOFError("VNC connection closed")
            buf.extend(chunk)
        return bytes(buf)

    def _handshake(self, password: str | None) -> None:
        ver = self._recv_exact(12)
        if not ver.startswith(b"RFB "):
            raise RuntimeError(f"Unexpected VNC banner: {ver!r}")
        self.sock.sendall(b"RFB 003.008\n")
        nsec = self._recv_exact(1)[0]
        if nsec == 0:
            rlen = struct.unpack(">I", self._recv_exact(4))[0]
            raise RuntimeError(self._recv_exact(rlen).decode("utf-8", "replace"))
        sec_types = list(self._recv_exact(nsec))
        if 1 in sec_types and not password:
            self.sock.sendall(bytes([1]))
        elif 2 in sec_types:
            if not password:
                raise RuntimeError(f"Server requires VNC password (sec_types={sec_types})")
            self.sock.sendall(bytes([2]))
            chal = self._recv_exact(16)
            self.sock.sendall(vnc_des_response(chal, password))
        elif 1 in sec_types:
            self.sock.sendall(bytes([1]))
        else:
            raise RuntimeError(f"Unsupported VNC security types: {sec_types}")
        res = struct.unpack(">I", self._recv_exact(4))[0]
        if res != 0:
            raise RuntimeError(f"VNC authentication failed (status={res})")

        # ClientInit (shared=1)
        self.sock.sendall(b"\x01")
        sinit = self._recv_exact(24)
        self.width, self.height = struct.unpack(">HH", sinit[:4])
        name_len = struct.unpack(">I", sinit[20:24])[0]
        self.name = self._recv_exact(name_len).decode("utf-8", "replace")

        # SetPixelFormat: 32bpp, depth 24, little-endian, true-colour, RGB888 (R=16,G=8,B=0 -> BGRX)
        pf = struct.pack(">BBBBHHHBBB3x", 32, 24, 0, 1, 255, 255, 255, 16, 8, 0)
        self.sock.sendall(b"\x00\x00\x00\x00" + pf)
        # SetEncodings: Raw (0) + DesktopSize (-223) + ExtendedDesktopSize (-308) + LastRect (-224)
        # Apple's _VZVNCServer requires DesktopSize/ExtendedDesktopSize pseudo-encoding support.
        encs = [0, -223, -308, -224]
        self.sock.sendall(struct.pack(f">BBH{len(encs)}i", 2, 0, len(encs), *encs))

    def screenshot(self, out_path: str) -> None:
        # Request full non-incremental framebuffer update
        self.sock.sendall(struct.pack(">BBHHHH", 3, 0, 0, 0, self.width, self.height))
        fb = bytearray(self.width * self.height * 3)
        deadline = time.time() + 20.0
        got_pixels = False
        while time.time() < deadline:
            msg_type = self._recv_exact(1)[0]
            if msg_type == 0:  # FramebufferUpdate
                self._recv_exact(1)
                nrects = struct.unpack(">H", self._recv_exact(2))[0]
                for _ in range(nrects):
                    rx, ry, rw, rh, enc = struct.unpack(">HHHHi", self._recv_exact(12))
                    if enc == -224:  # LastRect
                        break
                    if enc == -223:  # DesktopSize
                        self.width, self.height = rw, rh
                        fb = bytearray(self.width * self.height * 3)
                        self.sock.sendall(struct.pack(">BBHHHH", 3, 0, 0, 0, self.width, self.height))
                        continue
                    if enc == -308:  # ExtendedDesktopSize
                        num_screens = self._recv_exact(4)[0]
                        self._recv_exact(num_screens * 16)
                        self.width, self.height = rw, rh
                        fb = bytearray(self.width * self.height * 3)
                        self.sock.sendall(struct.pack(">BBHHHH", 3, 0, 0, 0, self.width, self.height))
                        continue
                    if enc != 0:
                        raise RuntimeError(f"Unexpected VNC encoding {enc}")
                    raw = self._recv_exact(rw * rh * 4)
                    for row in range(rh):
                        src_off = row * rw * 4
                        dst_off = ((ry + row) * self.width + rx) * 3
                        row_bytes = raw[src_off:src_off + rw * 4]
                        # BGRX -> RGB
                        fb[dst_off:dst_off + rw * 3:3] = row_bytes[2::4]
                        fb[dst_off + 1:dst_off + rw * 3:3] = row_bytes[1::4]
                        fb[dst_off + 2:dst_off + rw * 3:3] = row_bytes[0::4]
                    got_pixels = True
                if got_pixels:
                    break
            elif msg_type == 1:  # SetColourMapEntries
                self._recv_exact(3)
                n = struct.unpack(">H", self._recv_exact(2))[0]
                self._recv_exact(n * 6)
            elif msg_type == 2:  # Bell
                pass
            elif msg_type == 3:  # ServerCutText
                self._recv_exact(3)
                n = struct.unpack(">I", self._recv_exact(4))[0]
                self._recv_exact(n)
            else:
                raise RuntimeError(f"Unknown VNC server message type {msg_type}")
        write_png(out_path, self.width, self.height, bytes(fb))
        print(f"SCREENSHOT {out_path} {self.width}x{self.height}")

    def pointer(self, x: int, y: int, mask: int = 0) -> None:
        self.sock.sendall(struct.pack(">BBHH", 5, mask, x, y))

    def click(self, x: int, y: int, button: int = 1, count: int = 1) -> None:
        self.pointer(x, y, 0)
        time.sleep(0.05)
        for _ in range(count):
            self.pointer(x, y, button)
            time.sleep(0.06)
            self.pointer(x, y, 0)
            time.sleep(0.08)

    def key_event(self, keysym: int, down: bool) -> None:
        self.sock.sendall(struct.pack(">BB2xI", 4, 1 if down else 0, keysym))

    def press_combo(self, combo: str) -> None:
        parts = [p.strip().lower() for p in combo.split("+")]
        syms = []
        for p in parts:
            if p in KEYSYMS:
                syms.append(KEYSYMS[p])
            elif len(p) == 1:
                syms.append(ord(p))
            else:
                raise ValueError(f"Unknown key: {p}")
        for s in syms:
            self.key_event(s, True)
            time.sleep(0.03)
        time.sleep(0.05)
        for s in reversed(syms):
            self.key_event(s, False)
            time.sleep(0.03)

    def type_text(self, text: str, delay: float = 0.04) -> None:
        for ch in text:
            if ch == "\n":
                self.press_combo("return")
                time.sleep(delay)
                continue
            need_shift = ch in SHIFT_CHARS
            if need_shift:
                self.key_event(KEYSYMS["shift"], True)
                time.sleep(0.015)
            self.key_event(ord(ch), True)
            time.sleep(0.02)
            self.key_event(ord(ch), False)
            if need_shift:
                time.sleep(0.015)
                self.key_event(KEYSYMS["shift"], False)
            time.sleep(delay)

    def close(self) -> None:
        self.sock.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--password", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)

    s_shot = sub.add_parser("screenshot")
    s_shot.add_argument("out")

    s_click = sub.add_parser("click")
    s_click.add_argument("x", type=int)
    s_click.add_argument("y", type=int)
    s_click.add_argument("--double", action="store_true")

    s_move = sub.add_parser("move")
    s_move.add_argument("x", type=int)
    s_move.add_argument("y", type=int)

    s_key = sub.add_parser("key")
    s_key.add_argument("combo")

    s_type = sub.add_parser("type")
    s_type.add_argument("text")
    s_type.add_argument("--enter", action="store_true")
    s_type.add_argument("--delay", type=float, default=0.04)

    args = p.parse_args()
    cli = VNCClient(args.host, args.port, args.password)
    try:
        if args.cmd == "screenshot":
            cli.screenshot(args.out)
        elif args.cmd == "click":
            cli.click(args.x, args.y, count=2 if args.double else 1)
        elif args.cmd == "move":
            cli.pointer(args.x, args.y, 0)
        elif args.cmd == "key":
            cli.press_combo(args.combo)
        elif args.cmd == "type":
            cli.type_text(args.text, delay=args.delay)
            if args.enter:
                cli.press_combo("return")
    finally:
        cli.close()


if __name__ == "__main__":
    main()
