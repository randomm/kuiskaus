"""Unit tests for the dictation language toggle (issue #77)."""

import threading
from types import SimpleNamespace

from kuiskaus.dictation_language import DictationLanguageToggle


class FakeWhisper:
    """Mimics WhisperTranscriber's observable `language` attribute."""

    def __init__(self) -> None:
        self.language = "fi"


class FakeParakeet:
    """Multilingual transcribers carry no `language` attribute at all."""


def _app(transcriber: object) -> SimpleNamespace:
    return SimpleNamespace(_transcriber_lock=threading.Lock(), transcriber=transcriber)


def test_toggle_flips_state_and_applies_to_whisper() -> None:
    whisper = FakeWhisper()
    toggle = DictationLanguageToggle(_app(whisper))

    toggle.toggle(toggle.item)
    assert toggle.auto is True
    assert toggle.item.state == 1
    assert whisper.language is None

    toggle.toggle(toggle.item)
    assert toggle.auto is False
    assert toggle.item.state == 0
    assert whisper.language == "fi"


def test_toggle_ignores_transcribers_without_language() -> None:
    parakeet = FakeParakeet()
    toggle = DictationLanguageToggle(_app(parakeet))

    toggle.toggle(toggle.item)  # must not raise AttributeError
    assert toggle.auto is True
    assert not hasattr(parakeet, "language")


def test_constructor_kwargs_tracks_state() -> None:
    toggle = DictationLanguageToggle(_app(FakeWhisper()))
    assert toggle.constructor_kwargs() == {"language": "fi"}
    toggle.toggle(toggle.item)
    assert toggle.constructor_kwargs() == {"language": None}


def test_item_title_and_default_state() -> None:
    toggle = DictationLanguageToggle(_app(FakeWhisper()))
    assert toggle.item.title == "Auto-detect language"
    assert toggle.item.state == 0
    assert toggle.auto is False
