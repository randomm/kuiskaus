"""OpenAI-compatible loopback STT facade over the Transcriber backends.

Serves the FROZEN Freefall `whisper-local` contract (design spec §5,
2026-12-16): `POST /v1/audio/transcriptions` (multipart `file`: WAV RIFF
PCM mono int16, any rate → resampled to 16 kHz) and `GET /v1/models` on
stdlib `http.server` only — no new dependencies (docs/intent.md:22-24).

The pilot serves ONE boot-fixed resident model: `turbo`, with `whisper-1`
(Freefall's LOCAL_DEFAULT_MODEL, stt.py:39) as its only alias; any other
model name is a 400. A valid name whose model is not resident in this
process answers 503 `model_not_resident` — never served from another
model, never hot-swapped. The resident build mirrors the model_reload.py
factory shape (protocol check + load verification before commit).

Deployment: literal `127.0.0.1:8178` (a hostname is refused by the
client, stt.py:236-240), never 3xx, OpenAI error envelopes, 4 MiB body /
120 s audio caps answered before decode, queue bound 8 → fast 503.
Hostile clients are cut off, not accommodated: drain and socket reads
are capped (MAX_BODY_BYTES, SOCKET_TIMEOUT_S), never answered with 500.
"""

import io
import json
import re
import threading
import wave
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

from .audio_resample import assemble_audio
from .riff_wav import RiffContainerError, validate_riff_wav
from .transcriber import Transcriber, TranscriptionResult

#: Literal loopback bind — never a hostname (design spec §7, stt.py:236-240).
FACADE_HOST = "127.0.0.1"
FACADE_PORT = 8178
TRANSCRIPTION_PATH = "/v1/audio/transcriptions"
MODELS_PATH = "/v1/models"

#: Boot-fixed resident model for the pilot; `whisper-1` is Freefall's
#: default-model alias. Any other name is rejected with 400 (§5 FROZEN).
MODEL_NAME = "turbo"
MODEL_ALIASES = {"whisper-1": "turbo"}
RESPONSE_FORMATS = ("json", "text")

#: 120 s matches Freefall's MAX_TALK_S (session.py:202); both caps answer
#: 413 BEFORE decoding any samples.
MAX_AUDIO_S = 120.0
MAX_BODY_BYTES = 4 * 1024 * 1024

#: Waiters allowed to queue behind the single in-flight transcription;
#: the next request is refused fast (never block past the client's 60 s).
QUEUE_MAX = 8
MAX_INFLIGHT = QUEUE_MAX + 1

#: Per-connection socket read timeout, armed before the request line is
#: parsed: a stalled client must never pin a handler thread. Well above
#: an honest 4 MiB loopback upload, far below the client's 60 s patience.
SOCKET_TIMEOUT_S = 30.0

_MODEL_ENTRY = {"id": MODEL_NAME, "object": "model"}
_FIELD_NAME_RE = re.compile(r'name="([^"]*)"')


class MalformedRequest(Exception):
    """Bad request body/fields → 400 invalid_request_error."""


class AudioRejected(Exception):
    """Not a WAV RIFF PCM mono int16 → 400 (never guessed, §3 risk 6)."""


class AudioTooLong(Exception):
    """Audio beyond MAX_AUDIO_S → 413, refused before frame decode."""


class BodyTooLarge(Exception):
    """Request body beyond MAX_BODY_BYTES → 413, refused before decode."""


class ModelNotResident(Exception):
    """Valid model, not loaded in this process → fast 503, never a swap."""


class QueueFull(Exception):
    """More than QUEUE_MAX waiters → fast 503."""


def build_resident_transcriber(model_name: str = MODEL_NAME) -> Transcriber:
    """Factory in the model_reload.py:65-79 shape for the one boot-fixed
    model: construct, then the Transcriber protocol check. Load
    verification before commit lives in FacadeApp.pre_warm
    (model_reload.py:95-109). Never hot-swaps.
    """
    # Lazy import: unit tests and GET /v1/models must not pull in MLX.
    from .whisper_transcriber import WhisperTranscriber

    transcriber = WhisperTranscriber(model_name=model_name)
    if not isinstance(transcriber, Transcriber):
        raise TypeError(
            f"Transcriber implementation {type(transcriber)} does not "
            "satisfy the Transcriber protocol"
        )
    return transcriber


def decode_wav_audio(data: bytes) -> np.ndarray:
    """WAV RIFF PCM mono int16, any rate → float32 mono at TARGET_RATE.

    Reuses the recorder-side pipeline as-is (Prefer Existing): stdlib
    `wave` reads PCM only (float32/compressed containers raise → 400,
    never guessed), then `assemble_audio` (audio_resample.py) feeds the
    exact float32/16 kHz shape stop_recording() gives the transcribers.
    """
    try:
        validate_riff_wav(data)
        with wave.open(io.BytesIO(data), "rb") as wav_file:
            if wav_file.getnchannels() != 1:
                raise AudioRejected("WAV must be mono")
            if wav_file.getsampwidth() != 2:
                raise AudioRejected("WAV must be 16-bit PCM")
            if wav_file.getcomptype() != "NONE":
                raise AudioRejected("WAV must be uncompressed PCM")
            rate = wav_file.getframerate()
            if rate <= 0:
                raise AudioRejected("WAV has an invalid sample rate")
            frames_count = wav_file.getnframes()
            if frames_count / rate > MAX_AUDIO_S:
                raise AudioTooLong(f"audio is longer than the {MAX_AUDIO_S:.0f} s cap")
            frames = wav_file.readframes(frames_count)
            frame_bytes = wav_file.getnchannels() * wav_file.getsampwidth()
            expected = frames_count * frame_bytes
            # Truncation/partial sample: decoder would raise ValueError.
            if len(frames) % frame_bytes or len(frames) != expected:
                raise AudioRejected(
                    "WAV data chunk is truncated or ends on a partial sample"
                )
    except (wave.Error, EOFError, RiffContainerError, RuntimeError) as exc:
        # wave.py:155: crafted declared sizes raise a bare RuntimeError -> 400.
        raise AudioRejected(f"not a readable PCM WAV: {exc}") from exc
    return assemble_audio([frames], rate)


def _error_envelope(
    message: str, etype: str, code: str | None = None
) -> dict[str, object]:
    """OpenAI error envelope: {"error": {message, type, param, code}}."""
    return {"error": {"message": message, "type": etype, "param": None, "code": code}}


def _safe_log_line(text: str) -> str:
    """Control bytes (ESC/BEL/CR/LF, ...) in client-influenced log text
    become spaces: no log forging, no ANSI on the owner's terminal."""
    return "".join(c if c.isprintable() else " " for c in text)


def _boundary_from_content_type(ctype: str) -> str:
    parts = ctype.split(";")
    if not parts or parts[0].strip().lower() != "multipart/form-data":
        raise MalformedRequest("expected a multipart/form-data body")
    for param in parts[1:]:
        key, _, value = param.partition("=")
        if key.strip().lower() == "boundary":
            boundary = value.strip().strip('"')
            if boundary:
                return boundary
    raise MalformedRequest("multipart/form-data is missing its boundary")


def _parse_multipart(body: bytes, boundary: str) -> dict[str, bytes]:
    """Parse form fields in memory: name → value bytes.

    `filename` parameters are deliberately never read: they must not be
    usable as a path, and nothing here ever touches disk.
    """
    try:
        delimiter = b"--" + boundary.encode("ascii")
    except UnicodeEncodeError as exc:
        raise MalformedRequest(f"multipart boundary is not ASCII: {exc}") from exc
    fields: dict[str, bytes] = {}
    for chunk in body.split(delimiter):
        if chunk in (b"", b"\r\n") or chunk.startswith(b"--"):
            continue  # preamble / closing delimiter / epilogue
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        if chunk.endswith(b"\r\n"):
            chunk = chunk[:-2]
        head, sep, payload = chunk.partition(b"\r\n\r\n")
        if not sep:
            continue
        disposition = ""
        for line in head.decode("utf-8", "replace").split("\r\n"):
            key, colon, value = line.partition(":")
            if colon and key.strip().lower() == "content-disposition":
                disposition = value.strip()
        match = _FIELD_NAME_RE.search(disposition)
        if match:
            fields[match.group(1)] = payload
    if not fields:
        raise MalformedRequest("no form fields found in the multipart body")
    return fields


class FacadeApp:
    """Facade state: one boot-fixed resident model, one app-level lock
    across transcribe() (mirrors menubar.py:349), and a bounded queue.
    """

    def __init__(
        self,
        transcriber_factory: Callable[[], Transcriber] = (build_resident_transcriber),
    ) -> None:
        self._transcriber_factory = transcriber_factory
        self._transcriber: Transcriber | None = None
        self._ready = False
        self._transcribe_lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(MAX_INFLIGHT)
        self._slots_lock = threading.Lock()
        self.inflight = 0

    @property
    def is_ready(self) -> bool:
        return self._ready

    def pre_warm(self) -> None:
        """Build the boot-fixed resident model and verify its load
        completed before commit — the model_reload.py:95-109 shape
        (ensure_model_loaded, None-check, cleanup on a dead load).
        Requests answer 503 `model_not_resident` until this succeeds; a
        failed load leaves the facade 503 (fail closed), never serving
        from another model.
        """
        try:
            transcriber = self._transcriber_factory()
            ensure_loaded = getattr(transcriber, "ensure_model_loaded", None)
            if callable(ensure_loaded):
                ensure_loaded()
            if getattr(transcriber, "model", "loaded") is None:
                transcriber.cleanup()
                raise RuntimeError(f"Model {MODEL_NAME} failed to load")
        except Exception as exc:  # noqa: BLE001 - boot boundary; logged
            print(f"kuiskaus-facade: resident model failed to load: {exc}")
            return
        with self._transcribe_lock:
            self._transcriber = transcriber
            self._ready = True
        print(f"kuiskaus-facade: resident model ready ({MODEL_NAME})")

    def transcribe(
        self, audio: np.ndarray, language: str | None
    ) -> TranscriptionResult:
        """Single-flight transcription: never blocks past the queue bound."""
        transcriber = self._transcriber
        if not self._ready or transcriber is None:
            raise ModelNotResident(
                f"model {MODEL_NAME} is not resident yet (pre-warming or failed)"
            )
        if not self._slots.acquire(blocking=False):
            raise QueueFull(f"facade queue is full (max {QUEUE_MAX} queued)")
        with self._slots_lock:
            self.inflight += 1
        try:
            with self._transcribe_lock:
                try:
                    return transcriber.transcribe(audio, language=language)
                except RuntimeError as exc:
                    # Load-failure contract (whisper_transcriber.py:134,
                    # parakeet/voxtral equivalents) → fast 503, not 500.
                    raise ModelNotResident(str(exc)) from exc
        finally:
            with self._slots_lock:
                self.inflight -= 1
            self._slots.release()


class FacadeHandler(BaseHTTPRequestHandler):
    server_version = "kuiskaus-facade/1.0"
    sys_version = ""
    # Class attribute bound by make_server() via a per-app subclass.
    app: FacadeApp
    _body_consumed = False

    def setup(self) -> None:
        super().setup()
        self._arm_socket_timeout()

    def _arm_socket_timeout(self) -> None:
        self.connection.settimeout(SOCKET_TIMEOUT_S)

    def log_message(self, format: str, *args: Any) -> None:
        # Request line and status only: bodies, audio and transcripts
        # never reach the log (G2: voice stays on the Mac). Control
        # bytes are stripped by _safe_log_line (no ANSI, no forged lines).
        line = f"{self.command} {self.path} — {format % args}"
        print(f"kuiskaus-facade: {_safe_log_line(line)}")

    def do_GET(self) -> None:
        self._arm_socket_timeout()
        try:
            if self.path == MODELS_PATH:
                self._send_json(200, {"object": "list", "data": [_MODEL_ENTRY]})
            else:
                self._send_json(
                    404,
                    _error_envelope(f"unknown path {self.path}", "not_found_error"),
                )
        except TimeoutError:
            self._respond_timeout()

    def do_POST(self) -> None:
        self._arm_socket_timeout()
        if self.path != TRANSCRIPTION_PATH:
            self._fail(404, "not_found_error", f"unknown path {self.path}")
            return
        try:
            self._handle_post()
        except (MalformedRequest, AudioRejected) as exc:
            self._fail(400, "invalid_request_error", str(exc))
        except AudioTooLong as exc:
            self._fail(413, "invalid_request_error", str(exc), "audio_too_long")
        except BodyTooLarge as exc:
            self._fail(413, "invalid_request_error", str(exc), "body_too_large")
        except ModelNotResident as exc:
            self._fail(503, "server_error", str(exc), "model_not_resident")
        except QueueFull as exc:
            self._fail(503, "server_error", str(exc), "queue_full")
        except TimeoutError:  # before catch-all: never a 500 for stalls
            self._respond_timeout()
        except Exception as exc:  # noqa: BLE001 - request boundary; logged
            print(f"kuiskaus-facade: request failed: {exc}")
            self._fail(500, "server_error", "internal facade error")

    # -- internals ---------------------------------------------------------

    def _handle_post(self) -> None:
        length = self._read_content_length()
        if length > MAX_BODY_BYTES:
            raise BodyTooLarge("request body exceeds the 4 MiB cap")
        content_type = self.headers.get("Content-Type", "")
        boundary = _boundary_from_content_type(content_type)
        body = self.rfile.read(length)
        self._body_consumed = True
        fields = _parse_multipart(body, boundary)

        model = fields.get("model", b"").decode("utf-8", "replace").strip()
        if MODEL_ALIASES.get(model, model) != MODEL_NAME:
            raise MalformedRequest(
                f"unsupported model {model!r}: this facade serves the "
                f"boot-fixed model {MODEL_NAME!r} (alias: whisper-1)"
            )
        raw_format = fields.get("response_format")
        response_format = (
            "json"
            if raw_format is None
            else raw_format.decode("utf-8", "replace").strip()
        )
        if response_format not in RESPONSE_FORMATS:
            raise MalformedRequest(
                f"unsupported response_format {response_format!r}: use json or text"
            )
        raw_language = fields.get("language")
        language = (
            raw_language.decode("utf-8", "replace").strip()
            if raw_language is not None
            else ""
        )
        audio_bytes = fields.get("file")
        if audio_bytes is None:
            raise MalformedRequest('multipart body must contain a "file" part')

        audio = decode_wav_audio(audio_bytes)
        result = self.app.transcribe(audio, language or None)
        # "text" is always present: a JSON body without it makes every
        # utterance silently "no speech" (stt.py:160, session.py:545).
        text = str(result.get("text", ""))
        if response_format == "text":
            self._send(200, "text/plain; charset=utf-8", text.encode("utf-8"))
            return
        payload: dict[str, object] = {"text": text}
        if "language" in result:
            payload["language"] = result["language"]
        if "segments" in result:
            payload["segments"] = result["segments"]
        self._send_json(200, payload)

    def _read_content_length(self) -> int:
        raw = self.headers.get("Content-Length")
        if raw is None:
            raise MalformedRequest("missing Content-Length")
        try:
            length = int(raw)
        except ValueError as exc:
            raise MalformedRequest(f"invalid Content-Length {raw!r}") from exc
        if length < 0:
            raise MalformedRequest("negative Content-Length")
        return length

    def _drain_body(self) -> None:
        """Consume an unread body so the client can read its response on
        the kept-open socket; a consumed body drains nothing. The drain
        is bounded by MAX_BODY_BYTES: an attacker-declared length past
        the cap is never read at all, and a short or stalled read
        closes the connection instead of trusting the client's bytes.
        """
        if self._body_consumed:
            return
        raw = self.headers.get("Content-Length")
        try:
            remaining = int(raw) if raw is not None else 0
        except ValueError:
            return
        if remaining > MAX_BODY_BYTES:
            self.close_connection = True
            return
        while remaining > 0:
            try:
                chunk = self.rfile.read(min(remaining, 1 << 16))
            except TimeoutError:
                self.close_connection = True
                return
            if not chunk:
                self.close_connection = True
                break
            remaining -= len(chunk)

    def _respond_timeout(self) -> None:
        """Stalled read: envelope + close; a client failure, never a 500."""
        self.close_connection = True
        try:
            self._send_json(
                400,
                _error_envelope(
                    f"request read stalled past {SOCKET_TIMEOUT_S:.0f} s",
                    "invalid_request_error",
                    "timeout",
                ),
            )
        except OSError as exc:
            print(f"kuiskaus-facade: could not answer timed-out request: {exc}")

    def _fail(
        self, status: int, etype: str, message: str, code: str | None = None
    ) -> None:
        self._drain_body()
        self._send_json(status, _error_envelope(message, etype, code))

    def _send(self, status: int, content_type: str, payload: bytes) -> None:
        # HTTP/1.0 (default): one request per connection, no keep-alive
        # threads; Content-Length always set, so no 3xx path exists.
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status: int, obj: object) -> None:
        self._send(
            status,
            "application/json",
            json.dumps(obj).encode("utf-8"),
        )


def make_server(
    app: FacadeApp,
    host: str = FACADE_HOST,
    port: int = FACADE_PORT,
) -> ThreadingHTTPServer:
    """Build (do not start) the facade HTTP server bound to host:port.
    Non-loopback hosts are refused: §7's loopback-only property is
    enforced by code, not convention."""
    if host != FACADE_HOST:
        raise ValueError(f"facade must bind literal {FACADE_HOST!r}, got {host!r}")

    class BoundFacadeHandler(FacadeHandler):
        pass

    BoundFacadeHandler.app = app
    return ThreadingHTTPServer((host, port), BoundFacadeHandler)


def main() -> None:
    app = FacadeApp()
    threading.Thread(target=app.pre_warm, daemon=True).start()
    httpd = make_server(app, FACADE_HOST, FACADE_PORT)
    print(
        f"kuiskaus-facade: listening on http://{FACADE_HOST}:{FACADE_PORT} "
        f"(model {MODEL_NAME}, 503 until resident)"
    )
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
