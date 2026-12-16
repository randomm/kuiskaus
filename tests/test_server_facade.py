"""Unit tests for the kuiskaus STT facade (spec §5 FROZEN contract, T-0a).

The facade is the OpenAI-compatible loopback endpoint Freefall's
`whisper-local` STT vendor talks to. The Transcriber is stubbed (injected
factory) so no MLX weights load and no network is touched: every request
hits an in-process http.server bound to loopback on an ephemeral port.
"""

import builtins
import http.client
import io
import json
import os
import struct
import threading
import time
import wave

import numpy as np
import pytest

from kuiskaus import server
from kuiskaus.audio_resample import TARGET_RATE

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


@pytest.fixture
def stub():
    return StubTranscriber()


@pytest.fixture
def prewarmed(stub):
    """Facade app whose resident model finished loading (pre_warm done)."""

    def factory():
        return stub

    application = server.FacadeApp(transcriber_factory=factory)
    application.pre_warm()
    return application


@pytest.fixture
def cold(stub):
    """Facade app that was never pre-warmed: model not resident."""

    def factory():
        return stub

    return server.FacadeApp(transcriber_factory=factory)


@pytest.fixture
def serve():
    """Start facade servers on 127.0.0.1 with an ephemeral port."""
    httpds = []

    def _serve(application):
        httpd = server.make_server(application, "127.0.0.1", 0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        httpds.append(httpd)
        return "127.0.0.1", httpd.server_address[1]

    yield _serve
    for httpd in httpds:
        httpd.shutdown()
        httpd.server_close()


# --- GET /v1/models (probe_local / freefall doctor, D12) --------------------


def test_models_endpoint_returns_openai_list(serve, prewarmed):
    status, hdrs, payload = http_request(serve(prewarmed), "GET", "/v1/models")
    assert status == 200
    assert hdrs["content-type"].startswith("application/json")
    obj = json.loads(payload)
    assert obj["object"] == "list"
    assert obj["data"] == [{"id": "turbo", "object": "model"}]


def test_models_endpoint_answers_before_pre_warm(serve, cold, stub):
    status, _, payload = http_request(serve(cold), "GET", "/v1/models")
    assert status < 400
    assert json.loads(payload)["data"][0]["id"] == "turbo"
    assert stub.ensure_calls == 0  # the probe must never trigger a load


# --- happy path + response_format -------------------------------------------


def test_transcription_returns_json_with_text(serve, prewarmed, stub):
    status, hdrs, payload = transcribe_post(serve(prewarmed), wav_bytes(0.5))
    assert status == 200
    assert hdrs["content-type"].startswith("application/json")
    assert json.loads(payload)["text"] == "moi"
    assert stub.entered == 1


def test_json_always_has_text_even_for_empty_backend_text(serve, prewarmed, stub):
    stub.text = ""
    status, _, payload = transcribe_post(serve(prewarmed), wav_bytes(0.5))
    assert status == 200
    body = json.loads(payload)
    assert "text" in body, "missing text key makes every utterance silent"
    assert body["text"] == ""


def test_text_response_format_returns_plain_text(serve, prewarmed, stub):
    status, hdrs, payload = transcribe_post(
        serve(prewarmed), wav_bytes(0.5), response_format="text"
    )
    assert status == 200
    assert hdrs["content-type"].startswith("text/plain")
    assert payload == b"moi"


def test_response_format_gate_rejects_other_values(serve, prewarmed, stub):
    status, _, payload = transcribe_post(
        serve(prewarmed), wav_bytes(0.5), response_format="verbose_json"
    )
    assert status == 400
    assert_envelope(payload, etype="invalid_request_error")
    assert stub.entered == 0


# --- frozen model set: {whisper-1 -> turbo, turbo}, else 400 -----------------


def test_model_set_accepts_turbo_and_whisper1_alias(serve, prewarmed, stub):
    addr = serve(prewarmed)
    for name in ("turbo", "whisper-1"):
        status, _, payload = transcribe_post(addr, wav_bytes(0.2), model=name)
        assert status == 200, name
        assert json.loads(payload)["text"] == "moi"
    assert stub.entered == 2


@pytest.mark.parametrize(
    "name",
    [
        "base",
        "small",
        "medium",
        "large",
        "parakeet",
        "voxtral",
        "whisper-large",
        "gpt-4",
        "TURBO",
        "",
    ],
)
def test_model_set_gate_rejects_everything_else(serve, prewarmed, stub, name):
    status, _, payload = transcribe_post(serve(prewarmed), wav_bytes(0.2), model=name)
    assert status == 400, name
    assert_envelope(payload, etype="invalid_request_error")
    assert stub.entered == 0  # gate must fire before the backend


def test_missing_model_field_is_400(serve, prewarmed, stub):
    status, _, payload = transcribe_post(
        serve(prewarmed), wav_bytes(0.2), model=_MISSING
    )
    assert status == 400
    assert_envelope(payload, etype="invalid_request_error")
    assert stub.entered == 0


# --- language forwarding + ignored fields (OpenAI compat) --------------------


def test_language_forwarded_to_backend(serve, prewarmed, stub):
    addr = serve(prewarmed)
    status, _, _ = transcribe_post(addr, wav_bytes(0.2), language="en")
    assert status == 200
    assert stub.calls[-1][1] == {"language": "en"}
    transcribe_post(addr, wav_bytes(0.2), language=_MISSING)
    assert stub.calls[-1][1] == {"language": None}


def test_unknown_form_fields_are_ignored(serve, prewarmed, stub):
    status, _, payload = transcribe_post(
        serve(prewarmed),
        wav_bytes(0.2),
        extra_fields=[("prompt", b"ignore me"), ("temperature", b"0")],
    )
    assert status == 200
    assert json.loads(payload)["text"] == "moi"
    assert stub.calls[-1][1] == {"language": None}


def test_authorization_bearer_is_accepted_and_ignored(serve, prewarmed, stub):
    status, _, payload = transcribe_post(
        serve(prewarmed),
        wav_bytes(0.2),
        headers={"Authorization": "Bearer whatever"},
    )
    assert status == 200
    assert json.loads(payload)["text"] == "moi"


# --- 503 contract: model_not_resident + queue bound ---------------------------


def test_not_resident_before_pre_warm_is_fast_503(serve, cold, stub):
    addr = serve(cold)
    start = time.monotonic()
    status, _, payload = transcribe_post(addr, wav_bytes(0.2))
    elapsed = time.monotonic() - start
    assert status == 503
    assert elapsed < 1.0, "must fail fast, never block into client timeout"
    assert_envelope(payload, code="model_not_resident")
    assert stub.entered == 0


def test_dead_backend_runtimeerror_is_503_model_not_resident(serve, prewarmed, stub):
    stub.error = RuntimeError("Whisper model not loaded")
    status, _, payload = transcribe_post(serve(prewarmed), wav_bytes(0.2))
    assert status == 503
    assert_envelope(payload, code="model_not_resident")


def test_unexpected_backend_crash_is_500(serve, prewarmed, stub):
    stub.error = ValueError("boom")
    status, _, payload = transcribe_post(serve(prewarmed), wav_bytes(0.2))
    assert status == 500
    assert_envelope(payload)


def test_queue_bound_8_fast_503(serve, prewarmed, stub):
    addr = serve(prewarmed)
    stub.gate.clear()  # pin requests inside transcribe()
    results = []
    results_lock = threading.Lock()
    audio = wav_bytes(0.2)

    def fire():
        status, _, payload = transcribe_post(addr, audio)
        with results_lock:
            results.append((status, payload))

    threads = [threading.Thread(target=fire) for _ in range(9)]
    for t in threads:
        t.start()
    deadline = time.monotonic() + 5
    while prewarmed.inflight < 9 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert prewarmed.inflight == 9, "single slot + 8 queue slots"

    start = time.monotonic()
    status, _, payload = transcribe_post(addr, audio)
    elapsed = time.monotonic() - start
    assert status == 503, "10th concurrent request must be refused fast"
    assert elapsed < 1.0
    assert_envelope(payload)

    stub.gate.set()
    for t in threads:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in threads)
    statuses = sorted(s for s, _ in results) + [status]  # 10th = main's
    assert statuses.count(200) == 9
    assert statuses.count(503) == 1


def test_single_app_lock_serializes_transcriptions(serve, prewarmed, stub):
    addr = serve(prewarmed)
    stub.gate.clear()
    results = []
    results_lock = threading.Lock()
    audio = wav_bytes(0.2)

    def fire():
        status, _, _ = transcribe_post(addr, audio)
        with results_lock:
            results.append(status)

    threads = [threading.Thread(target=fire) for _ in range(4)]
    for t in threads:
        t.start()
    deadline = time.monotonic() + 5
    while stub.entered < 1 and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(0.15)  # window in which unlocked backends would run together
    assert stub.active == 1, "one app-level lock: single-flight transcribe"
    stub.gate.set()
    for t in threads:
        t.join(timeout=10)
    assert sorted(results) == [200, 200, 200, 200]
    assert stub.max_active == 1


# --- caps: 4 MiB body / 120 s audio, both refused before decode ---------------


def test_body_over_4mib_is_413_before_decode(serve, prewarmed, stub, monkeypatch):
    calls = []

    def spy_open(*args, **kwargs):
        calls.append(args)
        raise AssertionError("must not decode past the body cap")

    big = wav_bytes(90, rate=24000)  # 90 s @ 24 kHz mono PCM16 = 4.32 MB
    assert len(big) > 4 * 1024 * 1024
    monkeypatch.setattr("wave.open", spy_open)
    status, _, payload = transcribe_post(serve(prewarmed), big)
    assert status == 413
    assert_envelope(payload)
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


# --- audio pipeline reuse (wave + resample_to_target) ---------------------------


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
