"""Shared helpers for the test_server_facade test modules (T-0a, PR #80).

Unit tests for the kuiskaus STT facade -- the OpenAI-compatible loopback
endpoint Freefall's `whisper-local` STT vendor talks to (spec §5 FROZEN).
The Transcriber is stubbed (injected factory) so no MLX weights load and
no network is touched: every request hits an in-process http.server
bound to loopback on an ephemeral port. Mirrors the split precedent of
tests/support_audio_recorder.py (issue #70).

Raw-socket helpers (raw_http_request / post_declaring_length) exist
because http.client cannot declare a Content-Length beyond the bytes it
actually sends, and must not die on the facade's bounded-drain hang-up
-- a server that closes over an oversized declared body is the fix, not
a failure to tolerate.
"""

import http.client
import io
import json
import socket
import struct
import threading
import time
import wave

BOUNDARY = "----kuiskausFacadeTestBoundary"
_MISSING = object()


class StubTranscriber:
    """Transcriber-protocol stub. `gate` lets queue tests pin requests
    inside transcribe(); `error` simulates a dead backend raising."""

    def __init__(self, text="moi", error=None):
        self.text = text
        self.error = error
        self.calls: list = []
        self.ensure_calls = 0
        self.cleanup_calls = 0
        self.gate = threading.Event()
        self.gate.set()
        self.entered = 0
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def ensure_model_loaded(self):
        self.ensure_calls += 1

    def transcribe(self, audio, **kwargs):
        with self._lock:
            self.entered += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.error is not None:
                raise self.error
            assert self.gate.wait(10), "test gate never opened"
            time.sleep(0.02)  # overlap window for the serialization checks
            self.calls.append((audio, kwargs))
            return {"text": self.text}
        finally:
            with self._lock:
                self.active -= 1

    def cleanup(self):
        self.cleanup_calls += 1


def wav_bytes(seconds, rate=16000, channels=1, sampwidth=2, amplitude=16384):
    """Real RIFF PCM WAV via stdlib wave (mono unless channels=2)."""
    samples = int(seconds * rate) * channels
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(rate)
        w.writeframes(struct.pack("<h", amplitude) * samples)
    return buf.getvalue()


def raw_riff_wav(audio_format, channels, sampwidth, rate, nframes):
    """Hand-built RIFF header with an arbitrary WAV format tag."""
    payload = bytes(nframes * channels * sampwidth)
    fmt = struct.pack(
        "<4sI6H",
        b"fmt ",
        16,
        audio_format,
        channels,
        rate,
        rate * channels * sampwidth,
        channels * sampwidth,
        sampwidth * 8,
    )
    data = struct.pack("<4sI", b"data", len(payload))
    body = b"WAVE" + fmt + data + payload
    return struct.pack("<4sI", b"RIFF", len(body)) + body


def crafted_wav(
    *,
    fmt_declared: int = 16,
    fmt_packed: bytes | None = None,
    data_declared: int | None = None,
    data_packed: bytes | None = None,
    pre_chunks: tuple[tuple[bytes, int, bytes], ...] = (),
) -> bytes:
    """Hand-built RIFF/WAVE whose declared chunk sizes may lie.

    Defaults to an honest 0.2 s mono PCM16 @16 kHz container; each test
    overrides one field to craft the shapes stdlib wave mishandles:
    odd-declared data (silent 200), out-of-container sizes or a short
    fmt (bare RuntimeError, wave.py:155). The RIFF size is always
    written honestly so one lying field stays isolated.
    """
    if fmt_packed is None:  # HHIIHH: tag, ch, rate, byterate, align, bits
        fmt_packed = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    if data_packed is None:
        data_packed = struct.pack("<h", 16384) * 3200
    if data_declared is None:
        data_declared = len(data_packed)
    body = b"WAVE"
    for chunk_id, declared, packed in pre_chunks:
        body += chunk_id + struct.pack("<I", declared) + packed
    body += b"fmt " + struct.pack("<I", fmt_declared) + fmt_packed
    body += b"data" + struct.pack("<I", data_declared) + data_packed
    return struct.pack("<4sI", b"RIFF", len(body)) + body


def multipart_body(fields):
    """fields: list of (name, filename|None, value bytes) -> (ctype, body)."""
    parts = []
    for name, filename, value in fields:
        disp = f'Content-Disposition: form-data; name="{name}"'
        if filename is not None:
            disp += f'; filename="{filename}"'
        head = f"--{BOUNDARY}\r\n{disp}\r\n\r\n".encode()
        parts.append(head + value + b"\r\n")
    body = b"".join(parts) + f"--{BOUNDARY}--\r\n".encode()
    return f"multipart/form-data; boundary={BOUNDARY}", body


def http_request(addr, method, path, body=None, headers=None, timeout=10.0):
    conn = http.client.HTTPConnection(addr[0], addr[1], timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        status, payload = resp.status, resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
    finally:
        conn.close()
    return status, hdrs, payload


def transcribe_post(
    addr,
    audio,
    *,
    model="turbo",
    response_format="json",
    language=_MISSING,
    extra_fields=(),
    filename="audio.wav",
    headers=None,
):
    fields = []
    if model is not _MISSING:
        fields.append(("model", None, str(model).encode()))
    if response_format is not _MISSING:
        fields.append(("response_format", None, response_format.encode()))
    if language is not _MISSING:
        fields.append(("language", None, str(language).encode()))
    fields += [(name, None, val) for name, val in extra_fields]
    fields.append(("file", filename, audio))
    ctype, body = multipart_body(fields)
    hdrs = {"Content-Type": ctype}
    if headers:
        hdrs.update(headers)
    return http_request(
        addr, "POST", "/v1/audio/transcriptions", body=body, headers=hdrs
    )


def assert_envelope(payload, *, code=None, etype=None):
    """OpenAI error envelope shape: {"error": {message, type, param, code}}."""
    obj = json.loads(payload)
    err = obj["error"]
    assert isinstance(err["message"], str) and err["message"]
    assert isinstance(err["type"], str) and err["type"]
    assert "param" in err and "code" in err
    if code is not None:
        assert err["code"] == code
    if etype is not None:
        assert err["type"] == etype


def raw_http_request(addr, request_bytes, read_timeout=10.0):
    """Send raw bytes on a fresh socket; return (elapsed, status, body).

    Reads until the server closes the connection: a hang-up after the
    response is part of the contract (bounded drain / timeout cut-off),
    so an early close is data, not an error. read_timeout bounds the
    whole read loop so a misbehaving server fails, never wedges, a test.
    """
    start = time.monotonic()
    sock = socket.create_connection(addr, timeout=read_timeout)
    try:
        try:
            sock.sendall(request_bytes)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the server hung up on us mid-send: that IS the fix
        chunks = []
        while True:
            try:
                data = sock.recv(65536)
            except (TimeoutError, ConnectionResetError):
                break  # hang-up mid-flight is the fix, not a test failure
            if not data:
                break
            chunks.append(data)
        elapsed = time.monotonic() - start
    finally:
        sock.close()
    response = b"".join(chunks)
    head, _, body = response.partition(b"\r\n\r\n")
    status = int(head.split(b" ", 2)[1]) if head else 0
    return elapsed, status, body


def post_declaring_length(addr, declared, body=b"", path="/v1/audio/transcriptions"):
    """POST with a declared Content-Length independent of bytes sent."""
    head = (
        f"POST {path} HTTP/1.1\r\n"
        "Host: facade\r\n"
        f"Content-Type: multipart/form-data; boundary={BOUNDARY}\r\n"
        f"Content-Length: {declared}\r\n"
        "\r\n"
    ).encode()
    return raw_http_request(addr, head + body)
