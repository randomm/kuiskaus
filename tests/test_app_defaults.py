"""Startup-default tests for the CLI app (issue #75)."""

import sys
from unittest.mock import patch

import pytest

import kuiskaus.app as app_module
from tests.test_app import _install_stubs


def test_cli_default_is_whisper_finnish(monkeypatch: pytest.MonkeyPatch):
    """Drives main() with bare argv — the real CLI entry point — not the
    constructor default (issue #75 review: main() had its own default)."""
    _install_stubs(monkeypatch)
    recorded = []

    class SpyTranscriber:
        # Real class: the isinstance(..., Transcriber) guard rejects
        # MagicMock instances, so construction kwargs must be recorded
        # by a genuine implementation.
        def __init__(self, model_name="turbo", device=None, language=None):
            recorded.append({"model_name": model_name, "language": language})

        def transcribe(self, audio, **kwargs) -> dict:
            return {"text": ""}

        def cleanup(self) -> None:
            pass

    monkeypatch.setattr(sys, "argv", ["prog"])
    with (
        patch.object(app_module, "check_apple_silicon", return_value=True),
        patch.object(app_module, "AudioRecorder"),
        patch.object(app_module, "ParakeetTranscriber"),
        patch.object(app_module, "WhisperTranscriber", SpyTranscriber),
        patch.object(app_module, "TextInserter"),
        patch.object(app_module, "HotkeyListener"),
    ):
        app_module.main()
    assert recorded == [{"model_name": "turbo", "language": "fi"}]
