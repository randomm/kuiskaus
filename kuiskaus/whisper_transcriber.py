import threading
import time

import mlx_whisper
import numpy as np
from huggingface_hub import snapshot_download

from .audio_resample import TARGET_RATE
from .transcriber import TranscriptionResult

# Issue #75: Finnish is the default dictation language (bake-off winner,
# docs/superpowers/specs/2026-12-10-finnish-dictation-quality-design.md).
DEFAULT_WHISPER_LANGUAGE = "fi"

# Pinned (repo, revision) pairs — a model switch must load the exact repo
# state that was evaluated. Unknown names fall back to an unpinned legacy
# lookup (empty revision) rather than failing.
PINNED_MODEL_PATHS = {
    "turbo": (
        "mlx-community/whisper-large-v3-turbo",
        "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb",
    ),
    "large": (
        "mlx-community/whisper-large-v3-mlx",
        "49e6aa286ad60c14352c404340ded53710378a11",
    ),
    "base": (
        "mlx-community/whisper-base-mlx",
        "1e3e249fb8d01c655324bd6841b1deadffd6d04c",
    ),
    "small": (
        "mlx-community/whisper-small-mlx",
        "45f3915923c7a79a5a5b5a7d909d39aeb0e5630e",
    ),
    "medium": (
        "mlx-community/whisper-medium",
        "29c89182c8557049c004210f96febc8b5ee97c89",
    ),
}


class WhisperTranscriber:
    def __init__(
        self,
        model_name: str = "turbo",
        device: str | None = None,
        language: str | None = None,
    ):
        """
        Initialize Whisper transcriber for Apple Silicon

        Args:
            model_name: Model size - for V3 Turbo use "turbo"
            device: Ignored (kept for API compatibility)
            language: Pinned language code (default DEFAULT_WHISPER_LANGUAGE);
                None means "use the default", auto-detect is opt-out only
        """
        self.model_name = model_name
        self.language = DEFAULT_WHISPER_LANGUAGE if language is None else language
        self.model = None
        self._model_path: str | None = None
        self.model_lock = threading.Lock()

        # Map model names to pinned (repo, revision) pairs
        self.model_paths = PINNED_MODEL_PATHS

        # Load model in background
        self.load_thread = threading.Thread(target=self._load_model)
        self.load_thread.start()

    def _resolve(self) -> tuple[str, str]:
        """Repo + revision for this model name (unpinned legacy fallback)."""
        return self.model_paths.get(
            self.model_name, (f"mlx-community/whisper-{self.model_name}", "")
        )

    def _load_model(self):
        """Resolve the pinned snapshot locally, then load the MLX model"""
        print(f"Loading Whisper model: {self.model_name}")
        print("Using MLX-optimized Whisper for Apple Silicon")
        start_time = time.time()

        repo, rev = self._resolve()
        path = snapshot_download(repo_id=repo, revision=rev or None)
        self._model_path = str(path)

        with self.model_lock:
            self.model = mlx_whisper.load_models.load_model(str(path))

        load_time = time.time() - start_time
        print(f"Model loaded in {load_time:.2f} seconds")

    def ensure_model_loaded(self):
        """Ensure the model is loaded before transcription"""
        if self.load_thread.is_alive():
            print("Waiting for model to load...")
            self.load_thread.join()

    def transcribe(
        self,
        audio: np.ndarray,
        language: str | None = None,
        task: str = "transcribe",
        **kwargs,
    ) -> TranscriptionResult:
        """
        Transcribe audio to text using MLX Whisper

        Args:
            audio: Audio data as numpy array (float32, mono, 16kHz)
            language: Language code (e.g., 'en'); None uses the constructor pin
            task: "transcribe" or "translate" (to English)
            **kwargs: Additional arguments for MLX whisper

        Returns:
            Dictionary with transcription results
        """
        self.ensure_model_loaded()

        if len(audio) == 0:
            return {
                "text": "",
                "segments": [],
                "language": "en",
                "transcribe_time": 0.0,
                "audio_duration": 0.0,
                "rtf": 0.0,
            }

        if self.model is None:
            # A failed background load must not degrade into mlx_whisper
            # snapshot_download'ing the bare repo on the transcribe hot
            # path — offline-after-setup is the whole point of the pins.
            raise RuntimeError("Whisper model not loaded")

        # Ensure audio is the right format
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Pad audio if too short (Whisper expects at least 0.1 seconds)
        min_length = int(0.1 * TARGET_RATE)  # 0.1 seconds at 16kHz
        if len(audio) < min_length:
            audio = np.pad(audio, (0, min_length - len(audio)), mode="constant")

        with self.model_lock:
            start_time = time.time()

            # Warm path: never hit the network (issue #75) — the snapshot was
            # resolved to a local dir in _load_model.
            path_or_hf_repo = self._model_path or self._resolve()[0]
            effective_language = language if language is not None else self.language

            # MLX whisper parameters
            mlx_kwargs = {
                "verbose": kwargs.get("verbose", False),
                "temperature": kwargs.get("temperature", 0.0),
                "compression_ratio_threshold": kwargs.get(
                    "compression_ratio_threshold", 2.4
                ),
                "logprob_threshold": kwargs.get("logprob_threshold", -1.0),
                "no_speech_threshold": kwargs.get("no_speech_threshold", 0.6),
                # Single-utterance push-to-talk: conditioning on previous
                # text is a decode-loop risk with no upside (issue #75).
                "condition_on_previous_text": kwargs.get(
                    "condition_on_previous_text", False
                ),
            }

            result = mlx_whisper.transcribe(
                audio,
                path_or_hf_repo=path_or_hf_repo,
                language=effective_language,
                task=task,
                **mlx_kwargs,
            )

            transcribe_time = time.time() - start_time

            # Add timing information
            result["transcribe_time"] = transcribe_time
            result["audio_duration"] = len(audio) / float(TARGET_RATE)
            result["rtf"] = (
                transcribe_time / result["audio_duration"]
            )  # Real-time factor

            return result

    def cleanup(self):
        """Clean up resources"""
        # MLX models don't need explicit cleanup
        if self.model:
            del self.model
            self.model = None
