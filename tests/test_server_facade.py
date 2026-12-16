"""test_server_facade tests, part 1 of 2 (T-0a, spec §5 FROZEN contract).

Endpoints, happy path, the frozen model / response_format gates, language
forwarding, and the 503 + queue-bound contract. Caps, input validation,
routing, the audio pipeline, disk safety, boot and the PR #80 hardening
tests live in tests/test_server_facade_2.py; fixtures are in
tests/conftest.py, helpers in tests/support_server_facade.py.
"""

import json
import threading
import time

import pytest

from tests.support_server_facade import (
    _MISSING,
    assert_envelope,
    http_request,
    transcribe_post,
    wav_bytes,
)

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
