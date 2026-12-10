# Finnish dictation quality (increment 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Finnish dictation the app default via Whisper large-v3-turbo with `language="fi"` pinned, deterministic decode options, and SHA-pinned model repos.

**Architecture:** Only `whisper_transcriber.py` gains logic (revision-resolved local snapshots, language default, options bundle); the default flip is two constructor call-sites plus menu labels. Parakeet stays selectable; no new dependencies.

**Tech Stack:** mlx-whisper, huggingface_hub (already a dependency via mlx-whisper), pytest + unittest.mock.

**Spec:** `docs/superpowers/specs/2026-12-10-finnish-dictation-quality-design.md`

**Issue:** #75 — https://github.com/randomm/kuiskaus/issues/75, branch `feature/issue-75-finnish-dictation-quality`

## Global Constraints

- Python 3.11+, Apple Silicon only, no Intel code.
- No new dependencies (huggingface_hub ships with mlx-whisper).
- Gates per AGENTS.md must pass before push: `./run_tests.sh`,
  `uv run ruff check kuiskaus/ tests/`, `uv run ty check kuiskaus/ tests/`,
  `uv run ruff format --check kuiskaus/ tests/`.
- Commits: Conventional Commits (`feat(transcriber): ...`, `fix(menubar): ...`); `Fixes #<N>` in PR body only.
- No offline-after-setup violation: no HTTP on the transcribe hot path.
- Module budget: files ≤500 lines.

### Revision pins (use these exact values)

| key | repo | revision |
|---|---|---|
| turbo | `mlx-community/whisper-large-v3-turbo` | `a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb` |
| large | `mlx-community/whisper-large-v3-mlx` | `49e6aa286ad60c14352c404340ded53710378a11` |
| base | `mlx-community/whisper-base-mlx` | `1e3e249fb8d01c655324bd6841b1deadffd6d04c` |
| small | `mlx-community/whisper-small-mlx` | `45f3915923c7a79a5a5b5a7d909d39aeb0e5630e` |
| medium | `mlx-community/whisper-medium` | `29c89182c8557049c004210f96febc8b5ee97c89` |

`base`, `small`, `large` fix pre-existing dead repo ids (the bare
`mlx-community/whisper-base|small|whisper-large-v3` do not exist — verified
404 via `HfApi.model_info`); pinning forces the correction, per the ticket's
Done-when item "every model_paths entry carries a 40-hex revision".

## Review Focus

- Warm-path HTTP: with `_model_path` resolved, `transcribe()` must never call `snapshot_download` (offline-after-setup) → Task 1 test `test_transcribe_makes_no_http_when_path_resolved`.
- Auto-detect regression: default Whisper language must be `"fi"`, never `None` → Task 1 `test_transcribe_pins_finnish_and_options_bundle`, Task 2 `test_startup_default_is_whisper_finnish`.
- Pin rot: someone replaces a `(repo, rev)` tuple with a bare string → Task 1 `test_every_model_path_carries_pinned_revision`.
- Reload path bypasses the fi pin (new menu size, forgotten language) → Task 2 `test_reload_passes_finnish_pin`.
- Explicit per-call override still works (`language="en"` → not silently fi) → Task 1 `test_transcribe_explicit_language_overrides_default`.

---

### Task 1: WhisperTranscriber — pins, language default, options bundle

**Files:**
- Modify: `kuiskaus/whisper_transcriber.py`
- Test: `tests/test_whisper_transcriber.py` (create)

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces:
  - `whisper_transcriber.DEFAULT_WHISPER_LANGUAGE = "fi"` (module constant)
  - `WhisperTranscriber(model_name: str = "turbo", device: str | None = None, language: str | None = None)`
  - `self.model_paths: dict[str, tuple[str, str]]` — values `(repo, revision)` exactly as the table above; unknown `model_name` falls back to `(f"mlx-community/whisper-{model_name}", "")` (no pin, legacy CLI path)
  - `self._model_path: str | None` — resolved local snapshot dir set by `_load_model`
  - `transcribe(audio, language=None, task="transcribe", **kwargs)` — `language` defaults to constructor value; `mlx_kwargs` gains `"condition_on_previous_text": kwargs.get("condition_on_previous_text", False)`

- [ ] **Step 1: Write the failing tests** in `tests/test_whisper_transcriber.py`, mirroring `tests/test_parakeet.py` style (construct with `_load_model` patched, set `.model`/`._model_path` after). Six tests:

```python
HEX40 = re.compile(r"^[0-9a-f]{40}$")

def _make(language=None):
    with patch("kuiskaus.whisper_transcriber.WhisperTranscriber._load_model"):
        t = WhisperTranscriber(language=language)
    t.load_thread.join(timeout=1)
    t.model = MagicMock()
    t._model_path = "/tmp/fake-snapshot"
    return t
```

  1. `test_every_model_path_carries_pinned_revision` — for `_make().model_paths.values()`, every value is a `(str, str)` tuple with `HEX40.match(rev)`; turbo == `a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb`.
  2. `test_load_model_downloads_pinned_revision` — patch `kuiskaus.whisper_transcriber.snapshot_download` (returns `Path("/tmp/snap")`) and `mlx_whisper.load_models.load_model`; construct `WhisperTranscriber(model_name="turbo")`, join load thread; assert `snapshot_download` called with `repo_id="mlx-community/whisper-large-v3-turbo", revision="a4aa..."`.
  3. `test_transcribe_pins_finnish_and_options_bundle` — `t = _make(language="fi")`; patch `kuiskaus.whisper_transcriber.mlx_whisper.transcribe` returning `{"text": "moi", "segments": []}`; `t.transcribe(np.ones(16000, dtype=np.float32))`; assert kwargs: `language == "fi"`, `condition_on_previous_text is False`, `temperature == 0.0`, `compression_ratio_threshold == 2.4`, `logprob_threshold == -1.0`, `no_speech_threshold == 0.6`, `path_or_hf_repo == "/tmp/fake-snapshot"`.
  4. `test_transcribe_explicit_language_overrides_default` — `t = _make(language="fi")`; `t.transcribe(audio, language="en")` → `language == "en"`.
  5. `test_transcribe_empty_audio_returns_empty` — `t.transcribe(np.array([], dtype=np.float32))` → `text == ""`, `rtf == 0.0`, and `mlx_whisper.transcribe` not called.
  6. `test_transcribe_makes_no_http_when_path_resolved` — `_make()` + patched transcribe; run `t.transcribe(audio)`; assert patched `snapshot_download` (module attr, patched to MagicMock) `assert_not_called()`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_whisper_transcriber.py -v`
Expected: FAIL (no `language` kwarg / `model_paths` values are strings / no `snapshot_download` symbol)

- [ ] **Step 3: Implement** in `kuiskaus/whisper_transcriber.py`

Add module constant `DEFAULT_WHISPER_LANGUAGE = "fi"` and `from huggingface_hub import snapshot_download`. Add `language` constructor param stored as `self.language` (default `DEFAULT_WHISPER_LANGUAGE` when `None`). Replace `self.model_paths` with the pinned table (tuples). In `_load_model`: look up `(repo, rev)`, `path = snapshot_download(repo_id=repo, revision=rev or None)`, set `self._model_path = str(path)`, load via `mlx_whisper.load_models.load_model(str(path))` (keep existing timing prints). In `transcribe`: `language = language if language is not None else self.language`; `path_or_hf_repo=self._model_path or <fallback repo lookup>`; add `condition_on_previous_text` kwarg as specified. Keep the empty-audio early return and dtype/padding logic untouched.

- [ ] **Step 4: Run tests, verify pass**

Run: `uv run pytest tests/test_whisper_transcriber.py -v` → all PASS
Run: `uv run pytest tests/ -q` → no regressions (existing `test_whisper.py` is a hardware script, not collected by `run_tests.sh` — leave it)

- [ ] **Step 5: Commit**

```bash
git add kuiskaus/whisper_transcriber.py tests/test_whisper_transcriber.py
git commit -m "feat(transcriber): pin whisper repos by revision, default fi language, deterministic decode options"
```

---

### Task 2: Flip the startup default (menu, reload path, CLI)

Depends on Task 1's `language` constructor kwarg.

**Files:**
- Modify: `kuiskaus/menubar.py` (import block ~19-23, `MODEL_CHOICES` 26-34, `__init__` 54)
- Modify: `kuiskaus/model_reload.py` (else branch :70)
- Modify: `kuiskaus/app.py` (`__init__` :37 default, else branch :58, docstring :42)
- Modify: `tests/support_menubar.py` (whisper stub :101-111, `_install_stubs` :145-155)
- Test: `tests/test_app.py` (fixture :79-82), `tests/test_menubar_2.py` or new `tests/test_menubar_3.py`

**Interfaces:**
- Consumes: `WhisperTranscriber(model_name, device, language)`, `DEFAULT_WHISPER_LANGUAGE` (Task 1).
- Produces: `MODEL_CHOICES` entries `("Whisper Turbo (Finnish, Default)", "turbo")` and `("Parakeet TDT 0.6B v3", "parakeet")` (marker moved, same keys).

- [ ] **Step 1: Write the failing tests**

In menubar tests (add to `tests/test_menubar_2.py` if it stays ≤500 lines, else create `tests/test_menubar_3.py`), using the conftest `app` fixture (which runs `support_menubar._install_stubs`):

  - `test_startup_default_is_whisper_finnish` — `assert type(app.transcriber).__name__ == "WhisperTranscriberStub"` and `app.transcriber.model_name == "turbo"` and `app.transcriber.language == "fi"`.
  - `test_reload_passes_finnish_pin` — `with patch("kuiskaus.model_reload.WhisperTranscriber") as ctor: app.change_model("small"); <join reload thread as existing reload tests do>`; assert `ctor.call_args.kwargs["language"] == "fi"`.

In `tests/test_app.py`: update the fixture at :79-82 to also
`patch.object(app_module, "WhisperTranscriber", return_value=mock_transcriber)`
so the app still constructs offline; add
`test_cli_default_is_whisper_finnish` asserting the no-arg `Kuiskaus()` path
constructs the patched `WhisperTranscriber` with `model_name="turbo",
language="fi"`.

Update `tests/support_menubar.py`:
`WhisperTranscriberStub.__init__(self, model_name="turbo", device=None, language=None)`
storing `self.language`, and `_install_stubs` additionally
`monkeypatch.setattr(_menubar, "WhisperTranscriber", whisper_cls)` (mirror
the Parakeet patch at :141; guard with the same try/ImportError pattern).

- [ ] **Step 2: Run, verify they fail**

Run: `uv run pytest tests/test_menubar_2.py -k "default or pin" tests/test_app.py -v`
Expected: startup-default FAILS (still Parakeet), reload-pin FAILS (no language kwarg passed)

- [ ] **Step 3: Implement**

`menubar.py`: add `from .whisper_transcriber import DEFAULT_WHISPER_LANGUAGE, WhisperTranscriber`; line 54 becomes
`self.transcriber: Transcriber = WhisperTranscriber(model_name="turbo", language=DEFAULT_WHISPER_LANGUAGE)`;
update the two labels in `MODEL_CHOICES`.
`model_reload.py:70`: `WhisperTranscriber(model_name=model_name, language=DEFAULT_WHISPER_LANGUAGE)` (add `DEFAULT_WHISPER_LANGUAGE` to the :12 import).
`app.py`: default `model_name: str = "turbo"` (docstring says so); else-branch passes `language=DEFAULT_WHISPER_LANGUAGE`; import constant from `.whisper_transcriber`.

- [ ] **Step 4: Run, verify pass**

Run: `uv run pytest tests/ -q` → PASS; then all four AGENTS.md gates.

- [ ] **Step 5: Commit**

```bash
git add kuiskaus/menubar.py kuiskaus/model_reload.py kuiskaus/app.py tests/
git commit -m "feat(menubar): default dictation backend to Whisper turbo pinned to Finnish"
```

---

### Task 3: Whole-branch verification

- [ ] **Step 1:** Run `./run_tests.sh`, `uv run ruff check kuiskaus/ tests/`, `uv run ty check kuiskaus/ tests/`, `uv run ruff format --check kuiskaus/ tests/` — quote outputs in the ledger; all must be green (no skips-as-pass).
- [ ] **Step 2:** Manual sanity (owner-run, non-gating): `./launch_kuiskaus.sh`, dictate one Finnish sentence with the default; status returns to 🟢 and pasted text is punctuated Finnish.
