"""Whisper dictation language selection (issue #77).

The #76 default pins Whisper to Finnish for every utterance; the owner
switches between Finnish and English dictation, one language per
stretch, and needs an explicit per-session choice. Session-scoped by
design — like the `Keep mic warm` opt-in, the choice resets to the
Finnish pin on restart.
"""

from typing import Any

import rumps

from .whisper_transcriber import DEFAULT_WHISPER_LANGUAGE


class DictationLanguageToggle:
    """Menu item + state for Whisper language: pinned `fi` vs auto-detect."""

    def __init__(self, app: Any) -> None:
        self._app = app
        self.auto = False
        self.item = rumps.MenuItem("Auto-detect language", callback=self.toggle)
        self.item.state = False

    def toggle(self, sender: rumps.MenuItem) -> None:
        self.auto = not self.auto
        sender.state = self.auto
        with self._app._transcriber_lock:
            self.apply_to(self._app.transcriber)

    def apply_to(self, transcriber: Any) -> None:
        """Set the transcriber's language to match the current choice.

        Callers hold the app's transcriber lock. The read of `auto` here
        is the authoritative one — `model_reload` applies at swap time, so
        a click during the (slow) model load still wins (issue #77
        review). Only Whisper carries a language pin; Parakeet and Voxtral
        are multilingual and have no `language` attribute.
        """
        if hasattr(transcriber, "language"):
            transcriber.language = None if self.auto else DEFAULT_WHISPER_LANGUAGE

    def constructor_kwargs(self) -> dict[str, Any]:
        """WhisperTranscriber kwargs honouring the current choice."""
        return {"language": None if self.auto else DEFAULT_WHISPER_LANGUAGE}
