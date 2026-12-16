"""test_server_facade tests, part 2 of 2 (T-0a, spec §5 FROZEN contract).

Caps, input validation, routing, the audio pipeline, disk safety and
boot -- plus the PR #80 hardening: bounded reject-path drain, socket
read timeout, console-safe logging, code-enforced loopback bind, the
odd/truncated WAV 400 and the hostile RIFF containers (odd/out-of-
container declared sizes: 400 envelope, never 500, never silently
served). Part 1 (endpoints, gates, 503/queue) is in
tests/test_server_facade.py; fixtures in tests/conftest.py, helpers in
tests/support_server_facade.py.
"""

import builtins
import json
import os
import socket
import struct
import threading
import time

import numpy as np
import pytest

from kuiskaus import server
from kuiskaus.audio_resample import TARGET_RATE
from kuiskaus.riff_wav import validate_riff_wav
from tests.support_server_facade import (
    BOUNDARY,
    assert_envelope,
    crafted_wav,
    http_request,
    multipart_body,
    post_declaring_length,
    raw_http_request,
    raw_riff_wav,
    transcribe_post,
    wav_bytes,
)

# --- caps: 4 MiB body / 120 s audio, both refused before decode ---------------


def test_body_over_4mib_is_413_before_decode(serve, prewarmed, stub, monkeypatch):
    calls = []

    def spy_open(*args, **kwargs):
        calls.append(args)
        raise AssertionError("must not decode past the body cap")

    big = wav_bytes(90, rate=24000)  # 90 s @ 24 kHz mono PCM16 = 4.32 MB
    assert len(big) > 4 * 1024 * 1024
    monkeypatch.setattr("wave.open", spy_open)
    _, multipart = multipart_body(
        [
            ("model", None, b"turbo"),
            ("response_format", None, b"json"),
            ("file", "audio.wav", big),
        ]
    )
    # Declare the honest over-cap length, send no body: the decision is
    # made from the header alone and the connection is cut -- the server
    # never chases the declared bytes (PR #80 drain cap).
    elapsed, status, payload = post_declaring_length(serve(prewarmed), len(multipart))
    assert status == 413
    assert elapsed < 2.0, "must answer from the header, not the body"
    assert_envelope(payload, code="body_too_large")
    assert calls == [], "413 must be answered before decoding"
    assert stub.entered == 0


def test_over_120s_is_413_before_inference(serve, prewarmed, stub):
    long_wav = wav_bytes(121, rate=8000)  # 1.94 MB, under the body cap
    assert len(long_wav) < 4 * 1024 * 1024
    status, _, payload = transcribe_post(serve(prewarmed), long_wav)
    assert status == 413
    assert_envelope(payload)
    assert stub.entered == 0


def test_119s_under_caps_is_served(serve, prewarmed, stub):
    status, _, payload = transcribe_post(serve(prewarmed), wav_bytes(119))
    assert status == 200
    assert json.loads(payload)["text"] == "moi"


# --- input validation: WAV + multipart ----------------------------------------


def test_non_wav_file_part_is_400(serve, prewarmed, stub):
    status, _, payload = transcribe_post(serve(prewarmed), b"this is not a wav")
    assert status == 400
    assert_envelope(payload, etype="invalid_request_error")
    status, _, _ = transcribe_post(serve(prewarmed), b"")
    assert status == 400
    assert stub.entered == 0


def test_stereo_wav_is_400(serve, prewarmed, stub):
    status, _, payload = transcribe_post(serve(prewarmed), wav_bytes(0.2, channels=2))
    assert status == 400
    assert_envelope(payload, etype="invalid_request_error")


def test_float32_wav_is_400(serve, prewarmed, stub):
    status, _, payload = transcribe_post(
        serve(prewarmed),
        raw_riff_wav(3, 1, 4, 16000, 100),  # IEEE_FLOAT
    )
    assert status == 400
    assert_envelope(payload, etype="invalid_request_error")
    assert stub.entered == 0


def test_missing_file_part_is_400(serve, prewarmed, stub):
    ctype, body = multipart_body([("model", None, b"turbo")])
    status, _, payload = http_request(
        serve(prewarmed),
        "POST",
        "/v1/audio/transcriptions",
        body=body,
        headers={"Content-Type": ctype},
    )
    assert status == 400
    assert_envelope(payload, etype="invalid_request_error")


def test_non_multipart_content_type_is_400(serve, prewarmed, stub):
    status, _, payload = http_request(
        serve(prewarmed),
        "POST",
        "/v1/audio/transcriptions",
        body=b"model=turbo",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert status == 400
    assert_envelope(payload, etype="invalid_request_error")
    status, _, _ = http_request(
        serve(prewarmed),
        "POST",
        "/v1/audio/transcriptions",
        body=b"junk",
        headers={"Content-Type": "multipart/form-data"},  # boundary missing
    )
    assert status == 400


# --- hostile RIFF containers: 400 envelope, never 500, never silently served ---


def test_odd_declared_data_chunk_is_400_never_silently_served(serve, prewarmed, stub):
    # stdlib wave computed nframes = chunksize // 2: a 101-byte
    # declaration answered 200 with the stray byte silently dropped.
    status, _, payload = transcribe_post(
        serve(prewarmed),
        crafted_wav(data_declared=101, data_packed=b"\x00\x40" * 51),
    )
    assert status == 400
    assert_envelope(payload, etype="invalid_request_error")
    assert stub.entered == 0, "an odd declared data size must never be served"


def test_junk_chunk_declaring_1gib_before_data_is_400(serve, prewarmed, stub):
    # Chunk.skip/seek raised a bare RuntimeError (wave.py:155) for a
    # declared size past the container -- an input fault answering 500.
    status, _, payload = transcribe_post(
        serve(prewarmed),
        crafted_wav(pre_chunks=((b"JUNK", 10**9, b"\x00" * 16),)),
    )
    assert status == 400
    assert_envelope(payload, etype="invalid_request_error")
    assert stub.entered == 0


def test_fmt_declared_16_with_12_packed_is_400(serve, prewarmed, stub):
    honest_fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    status, _, payload = transcribe_post(
        serve(prewarmed),
        crafted_wav(fmt_declared=16, fmt_packed=honest_fmt[:12]),
    )
    assert status == 400
    assert_envelope(payload, etype="invalid_request_error")
    assert stub.entered == 0


def test_bare_runtimeerror_from_wave_is_400_not_500(
    serve, prewarmed, stub, monkeypatch
):
    # The exact wave.py:155 shape -- RuntimeError with no args -- for
    # any input the walker might let through: still 400, never 500.
    audio = wav_bytes(0.2)  # build before patching wave.open

    def hostile_open(*args, **kwargs):
        raise RuntimeError

    monkeypatch.setattr("wave.open", hostile_open)
    status, _, payload = transcribe_post(serve(prewarmed), audio)
    assert status == 400
    assert_envelope(payload, etype="invalid_request_error")
    assert stub.entered == 0


def test_honest_1s_mono_pcm16_still_200(serve, prewarmed, stub):
    # The pre-validation walk must not touch the honest 200 path.
    addr = serve(prewarmed)
    for wav in (wav_bytes(1.0), crafted_wav()):
        status, _, payload = transcribe_post(addr, wav)
        assert status == 200
        assert json.loads(payload)["text"] == "moi"
    assert stub.entered == 2


def test_riff_walker_passes_honest_containers_with_extra_chunks():
    # Over-rejection guard: extra chunks and RIFF even-padding are fine.
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    body = b"WAVE"
    body += b"LIST" + struct.pack("<I", 5) + b"INFOx" + b"\x00"  # odd + pad
    body += b"fact" + struct.pack("<I", 4) + struct.pack("<I", 3200)
    body += b"fmt " + struct.pack("<I", 16) + fmt
    body += b"data" + struct.pack("<I", 6400) + struct.pack("<h", 16384) * 3200
    validate_riff_wav(struct.pack("<4sI", b"RIFF", len(body)) + body)


# --- routing: 404 envelope, never 3xx ------------------------------------------


def test_unknown_path_404_with_envelope(serve, prewarmed):
    addr = serve(prewarmed)
    for path in ("/v1/nope", "/", "/v1", "/v1/models/"):
        status, _, payload = http_request(addr, "GET", path)
        assert status == 404, path
        assert_envelope(payload, etype="not_found_error")


def test_never_redirects(serve, prewarmed, stub):
    addr = serve(prewarmed)
    _, valid_body = multipart_body(
        [
            ("model", None, b"turbo"),
            ("response_format", None, b"json"),
            ("file", "audio.wav", wav_bytes(0.2)),
        ]
    )
    attempts = [
        ("GET", "/", None, None),
        ("GET", "/v1/models/", None, None),
        ("GET", "/v1/audio/transcriptions", None, None),
        ("GET", "/v1/audio/transcriptions/", None, None),
        ("POST", "/v1/models", b"", {"Content-Type": "text/plain"}),
        (
            "POST",
            "/v1/audio/transcriptions/",
            valid_body,
            {"Content-Type": f"multipart/form-data; boundary={BOUNDARY}"},
        ),
        ("POST", "/v1/nope", b"", {"Content-Type": "text/plain"}),
    ]
    for method, path, body, headers in attempts:
        status, _, payload = http_request(
            addr, method, path, body=body, headers=headers
        )
        assert not 300 <= status < 400, f"{method} {path} answered {status}"
        if status >= 400:
            assert_envelope(payload)
    assert stub.entered == 0  # the trailing-slash POST must 404, not serve


# --- audio pipeline reuse (wave + assemble_audio) ------------------------------


def test_24khz_resampled_to_16k(serve, prewarmed, stub):
    status, _, _ = transcribe_post(serve(prewarmed), wav_bytes(1.0, rate=24000))
    assert status == 200
    audio, _kwargs = stub.calls[-1]
    assert audio.dtype == np.float32
    assert len(audio) == TARGET_RATE  # 1 s @ 24 kHz -> 16000 samples
    assert np.allclose(audio, 16384 / 32768.0)  # amplitude preserved


def test_16khz_passed_through_unchanged(serve, prewarmed, stub):
    status, _, _ = transcribe_post(serve(prewarmed), wav_bytes(0.5))
    assert status == 200
    audio, _kwargs = stub.calls[-1]
    assert audio.dtype == np.float32
    assert len(audio) == TARGET_RATE // 2


# --- disk / path safety ----------------------------------------------------------


def test_multipart_filename_never_used_as_path(
    serve, prewarmed, stub, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    real_open, real_os_open = builtins.open, os.open

    def guarded_open(file, *args, **kwargs):
        if "PWNED" in str(file):
            raise AssertionError("facade touched disk via multipart filename")
        return real_open(file, *args, **kwargs)

    def guarded_os_open(path, *args, **kwargs):
        if "PWNED" in str(path):
            raise AssertionError("facade touched disk via multipart filename")
        return real_os_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(os, "open", guarded_os_open)

    status, _, payload = transcribe_post(
        serve(prewarmed),
        wav_bytes(0.2),
        filename=f"{tmp_path / 'PWNED.wav'}",
    )
    assert status == 200
    assert json.loads(payload)["text"] == "moi"
    assert os.listdir(tmp_path) == []  # multipart never touches disk
    assert not (tmp_path / "PWNED.wav").exists()


# --- boot: pre-warm + literal loopback bind ---------------------------------------


def test_pre_warm_loads_resident_model(stub):
    def factory():
        return stub

    application = server.FacadeApp(transcriber_factory=factory)
    assert not application.is_ready
    application.pre_warm()
    assert application.is_ready
    assert stub.ensure_calls == 1


def test_pre_warm_failure_leaves_app_not_ready():
    def factory():
        raise RuntimeError("Model turbo failed to load")

    application = server.FacadeApp(transcriber_factory=factory)
    application.pre_warm()
    assert not application.is_ready


def test_main_binds_literal_loopback(monkeypatch):
    captured = {}
    pre_warmed = threading.Event()

    class FakeApp:
        def pre_warm(self):
            pre_warmed.set()

    class FakeHTTPD:
        def __init__(self, address, handler):
            captured["address"] = address
            captured["handler"] = handler

        def serve_forever(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr(server, "FacadeApp", FakeApp)
    monkeypatch.setattr(server, "ThreadingHTTPServer", FakeHTTPD)
    server.main()
    assert server.FACADE_HOST == "127.0.0.1"
    assert server.FACADE_PORT == 8178
    assert captured["address"] == ("127.0.0.1", 8178)
    assert pre_warmed.wait(2.0), "main must pre-warm the resident model"


# --- PR #80 hardening: bounded drain, socket timeout, safe logging ------------


def test_huge_declared_content_length_closes_fast(serve, prewarmed, stub):
    # The adjudicated DoS: a 4 GiB-declared malformed multipart body
    # must answer a fast 4xx and hang up, without the server ever
    # reading toward the declared gigabytes. The declared bytes never
    # arrive -- the decision comes from the header alone.
    elapsed, status, payload = post_declaring_length(serve(prewarmed), 4294967295)
    assert status == 413
    assert elapsed < 2.0, "server must not chase a declared gigabyte drain"
    assert_envelope(payload, code="body_too_large")
    assert stub.entered == 0


def test_stalled_headers_closed_by_socket_timeout(serve, prewarmed, monkeypatch):
    # Headers-only stall: the socket timeout armed in setup() must cut
    # the connection while http.server is still parsing, not pin the
    # handler thread forever.
    monkeypatch.setattr(server, "SOCKET_TIMEOUT_S", 0.5)
    addr = serve(prewarmed)
    start = time.monotonic()
    sock = socket.create_connection(addr, timeout=10.0)
    try:
        sock.sendall(b"GET /v1/models HTTP/1.1\r\nHost: facade\r\n")
        assert sock.recv(4096) == b"", "stalled request must be closed"
    finally:
        sock.close()
    assert time.monotonic() - start < 5.0


def test_stalled_body_answered_with_envelope_never_500(serve, prewarmed, monkeypatch):
    # Mid-body stall: the timeout is a client failure answered with the
    # error envelope + close -- explicitly never a 500.
    monkeypatch.setattr(server, "SOCKET_TIMEOUT_S", 1.0)
    head = (
        "POST /v1/audio/transcriptions HTTP/1.1\r\n"
        "Host: facade\r\n"
        f"Content-Type: multipart/form-data; boundary={BOUNDARY}\r\n"
        "Content-Length: 200000\r\n"
        "\r\n"
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="model"\r\n\r\n'
    )
    elapsed, status, payload = raw_http_request(serve(prewarmed), head.encode())
    assert status == 400, "a stalled read is a client failure, never a 500"
    assert_envelope(payload, code="timeout")
    assert elapsed < 5.0


def test_socket_timeout_is_documented_constant():
    assert server.SOCKET_TIMEOUT_S == 30.0
    assert "SOCKET_TIMEOUT_S" in (server.__doc__ or "")


def test_odd_or_truncated_data_chunk_is_400_not_500(serve, prewarmed, stub):
    # An odd frame byte count made np.frombuffer raise ValueError past
    # the caught set -- an input error answering 500 before PR #80.
    even = wav_bytes(0.2)
    for cut in (1, 2, 3):  # odd byte counts and a header/frame-count mismatch
        status, _, payload = transcribe_post(serve(prewarmed), even[:-cut])
        assert status == 400, f"truncated by {cut} byte(s)"
        assert_envelope(payload, etype="invalid_request_error")
    assert stub.entered == 0


def test_log_message_sanitizes_control_bytes(capsys):
    handler = object.__new__(server.FacadeHandler)
    handler.command = "POST"
    handler.path = '/v1/audio/transcriptions\x1b[31mPWNED\x07\r\nforged " 200 OK"'
    handler.log_message('"POST /v1/audio/transcriptions HTTP/1.1" 400 -')
    out = capsys.readouterr().out
    assert out.count("\n") == 1  # only print()'s own trailing newline survives
    assert "\x1b" not in out and "\x07" not in out and "\r" not in out
    assert "PWNED" in out  # sanitized, not dropped
    assert out.startswith("kuiskaus-facade:")


@pytest.mark.parametrize("host", ["0.0.0.0", "localhost", "::1", ""])
def test_make_server_refuses_any_host_but_literal_loopback(prewarmed, host):
    with pytest.raises(ValueError):
        server.make_server(prewarmed, host, 0)
