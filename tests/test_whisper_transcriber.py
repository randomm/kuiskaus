"""Tests for WhisperTranscriber (issue #75).

No module-level sys.modules stubbing: mlx_whisper and huggingface_hub are
real dependencies on Apple Silicon; tests patch at the module/method level
so nothing leaks into the shared pytest process and no HTTP happens.
"""

import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from kuiskaus.whisper_transcriber import WhisperTranscriber

HEX40 = re.compile(r"^[0-9a-f]{40}$")
TURBO_REPO = "mlx-community/whisper-large-v3-turbo"
TURBO_REV = "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"


def _make(language=None):
    with patch("kuiskaus.whisper_transcriber.WhisperTranscriber._load_model"):
        t = WhisperTranscriber(language=language)
    t.load_thread.join(timeout=1)
    t.model = MagicMock()
    t._model_path = "/tmp/fake-snapshot"
    return t


def test_every_model_path_carries_pinned_revision():
    t = _make()
    for key, value in t.model_paths.items():
        assert isinstance(value, tuple) and len(value) == 2, f"{key} not a tuple"
        repo, rev = value
        assert isinstance(repo, str) and repo.startswith("mlx-community/"), key
        assert HEX40.match(rev), f"{key} revision not pinned: {rev!r}"
    assert t.model_paths["turbo"] == (TURBO_REPO, TURBO_REV)


def test_load_model_downloads_pinned_revision():
    with (
        patch(
            "kuiskaus.whisper_transcriber.snapshot_download",
            return_value=Path("/tmp/snap"),
        ) as dl,
        patch("mlx_whisper.load_models.load_model") as load,
    ):
        t = WhisperTranscriber(model_name="turbo")
        t.load_thread.join(timeout=5)
    dl.assert_called_once_with(repo_id=TURBO_REPO, revision=TURBO_REV)
    load.assert_called_once_with("/tmp/snap")
    assert t._model_path == "/tmp/snap"


def test_transcribe_pins_finnish_and_options_bundle():
    t = _make(language="fi")
    audio = np.ones(16000, dtype=np.float32)
    with patch(
        "kuiskaus.whisper_transcriber.mlx_whisper.transcribe",
        return_value={"text": "moi", "segments": []},
    ) as tr:
        result = t.transcribe(audio)
    kwargs = tr.call_args.kwargs
    assert kwargs["language"] == "fi"
    assert kwargs["condition_on_previous_text"] is False
    assert kwargs["temperature"] == 0.0
    assert kwargs["compression_ratio_threshold"] == 2.4
    assert kwargs["logprob_threshold"] == -1.0
    assert kwargs["no_speech_threshold"] == 0.6
    assert kwargs["path_or_hf_repo"] == "/tmp/fake-snapshot"
    assert result["text"] == "moi"


def test_transcribe_explicit_language_overrides_default():
    t = _make(language="fi")
    audio = np.ones(16000, dtype=np.float32)
    with patch(
        "kuiskaus.whisper_transcriber.mlx_whisper.transcribe",
        return_value={"text": "x", "segments": []},
    ) as tr:
        t.transcribe(audio, language="en")
    assert tr.call_args.kwargs["language"] == "en"


def test_transcribe_empty_audio_returns_empty():
    t = _make()
    with patch("kuiskaus.whisper_transcriber.mlx_whisper.transcribe") as tr:
        result = t.transcribe(np.array([], dtype=np.float32))
    assert result["text"] == ""
    assert result["rtf"] == 0.0
    tr.assert_not_called()


def test_transcribe_raises_when_model_failed_to_load():
    """A failed background load must not silently fall back to the bare
    repo id — mlx_whisper would snapshot_download from the hub on the
    transcribe hot path, breaking offline-after-setup (issue #75 review)."""
    t = _make()
    t.model = None
    audio = np.ones(16000, dtype=np.float32)
    with (
        patch("kuiskaus.whisper_transcriber.mlx_whisper.transcribe") as tr,
        pytest.raises(RuntimeError, match="not loaded"),
    ):
        t.transcribe(audio)
    tr.assert_not_called()


def test_transcribe_makes_no_http_when_path_resolved():
    t = _make()
    audio = np.ones(16000, dtype=np.float32)
    with (
        patch("kuiskaus.whisper_transcriber.snapshot_download") as dl,
        patch(
            "kuiskaus.whisper_transcriber.mlx_whisper.transcribe",
            return_value={"text": "moi", "segments": []},
        ),
    ):
        t.transcribe(audio)
    dl.assert_not_called()
