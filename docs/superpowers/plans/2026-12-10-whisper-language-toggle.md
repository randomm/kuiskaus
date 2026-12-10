# Whisper dictation language toggle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a session-scoped "Auto-detect language" menu toggle so users can switch Whisper between Finnish-pinned (default, bake-off winner) and per-utterance auto-detection.

**Architecture:** A small `DictationLanguageToggle` class owns the rumps MenuItem, the `auto` flag, and live application of the choice to the current transcriber under the existing `_transcriber_lock`. `menubar.py` wires one item; `model_reload.py` constructs new Whisper instances from the current choice instead of always re-pinning `fi`. Parakeet/Voxtral have no `language` attribute and are untouched (duck-typed `hasattr` guard).

**Tech Stack:** Python 3.11+, rumps, pytest, uv; repo gates per AGENTS.md.

**Spec:** `docs/superpowers/specs/2026-12-10-finnish-dictation-quality-design.md` (increment-1 follow-up: owner-reported mixed-language regression after #76; issue #77).

## Global Constraints

- Apple Silicon only; no new dependencies; no `rumps.defaults`/NSUserDefaults persistence (session-scoped, matching the `keep_warm` idiom — deliberate owner-visible choice: auto resets to Finnish-pinned on app restart).
- Hard limit 500 lines per module; `menubar.py` is currently at exactly 500 — Task 2 must net ≤ 500.
- Gates before push: `./run_tests.sh`, `uv run ruff check kuiskaus/ tests/`, `uv run ty check kuiskaus/ tests/`, `uv run ruff format --check kuiskaus/ tests/`.
- Conventional Commits + the session's attribution lines; branch `feature/issue-77-whisper-language-toggle`; never push main; squash-merge only.

## Review Focus

- Toggle clicked while a transcription is in flight must not race the worker reading `transcriber.language` — toggle mutates only under `_transcriber_lock`; a reviewer must confirm lock discipline matches the transcribe path (menubar.py ~line 347).
- Parakeet/Voxtral active: clicking the item must not crash or corrupt them (`hasattr(t, "language")` guard; their objects have no `language` instance attribute — verified).
- Model switch after choosing Auto must keep Auto (reload constructs with `constructor_kwargs()`), and default startup must stay Finnish-pinned.
- No half-implemented persistence creeps in (no defaults reads/writes anywhere in the diff).
- Auto mode must reach mlx_whisper as `language=None` (not `"auto"` or omitted in a way that re-pins `fi`).

---

### Task 1: DictationLanguageToggle class

**Files:**
- Create: `kuiskaus/dictation_language.py`
- Test: `tests/test_dictation_language.py`

**Interfaces:**
- Consumes: `kuiskaus.whisper_transcriber.DEFAULT_WHISPER_LANGUAGE` (str, `"fi"`).
- Produces: `class DictationLanguageToggle` — `__init__(self, app)` (stores app; `self.auto: bool = False`; `self.item = rumps.MenuItem("Auto-detect language", callback=self.toggle)` with `item.state = False`); `toggle(self, sender)` flips `auto`, sets `sender.state`, then under `app._transcriber_lock` sets `app.transcriber.language` to `None` (auto) or `DEFAULT_WHISPER_LANGUAGE` when `hasattr(app.transcriber, "language")`; `constructor_kwargs(self) -> dict` → `{"language": None if self.auto else DEFAULT_WHISPER_LANGUAGE}`.

- [ ] **Step 1: Write the failing tests** in `tests/test_dictation_language.py` (real objects, no mocks beyond a SimpleNamespace app and two fake transcriber classes — `FakeWhisper` with `language = "fi"`, `FakeParakeet` with none):
  - `test_toggle_flips_state_and_applies_to_whisper` — after `tog.toggle(tog.item)`: `auto is True`, `item.state is True`, fake `.language is None`; second toggle returns it to `"fi"` / state False.
  - `test_toggle_ignores_transcribers_without_language` — FakeParakeet: no AttributeError, `auto` still flips.
  - `test_constructor_kwargs_tracks_state` — `{"language": "fi"}` initially, `{"language": None}` after one toggle.
  - `test_item_title_and_default_state` — title `"Auto-detect language"`, `state is False`, `auto is False`.

- [ ] **Step 2: Run tests to verify they fail** — Run: `uv run pytest tests/test_dictation_language.py -v` Expected: collection error / `ModuleNotFoundError: kuiskaus.dictation_language`.

- [ ] **Step 3: Implement `kuiskaus/dictation_language.py`** — the class above, imports only `rumps` and `DEFAULT_WHISPER_LANGUAGE`; ~35 lines; one-line module docstring naming the regression it fixes (owner-switches-language-per-session).

- [ ] **Step 4: Run tests to verify they pass** — Run: `uv run pytest tests/test_dictation_language.py -v` Expected: 4 passed.

- [ ] **Step 5: Commit** — `git add kuiskaus/dictation_language.py tests/test_dictation_language.py && git commit -m "feat(transcriber): add dictation language toggle state"`

### Task 2: Menu wiring + reload honouring + line budget

**Files:**
- Modify: `kuiskaus/menubar.py` (import; after the keep_warm block: construct `self.dictation = DictationLanguageToggle(self)` and `self.menu.add(self.dictation.item)`; trim three single-word section comments — `# Stats`, `# About`, `# Quit` — to net ≤ 500 lines)
- Modify: `kuiskaus/model_reload.py` (Whisper construction branch: replace `language=DEFAULT_WHISPER_LANGUAGE` with `**self.dictation.constructor_kwargs()`; drop the now-unused import)
- Test: `tests/test_menubar_2.py` (append), `tests/support_menubar.py` (ensure `WhisperTranscriberStub` stores `self.language` from its constructor kwarg)

**Interfaces:**
- Consumes: Task 1's `DictationLanguageToggle` (`item`, `toggle`, `auto`, `constructor_kwargs`).
- Produces: `app.dictation` (the toggle) — read by `model_reload._reload_model`'s Whisper branch.

- [ ] **Step 1: Write the failing tests** appended to `tests/test_menubar_2.py` (real construction under `_install_stubs`, same pattern as `test_startup_default_is_whisper_finnish`):
  - `test_menu_has_auto_detect_item` — the built menu contains an item titled `"Auto-detect language"`; invoking its callback flips `cast(Any, app.dictation).auto`.
  - `test_startup_language_stays_pinned` — a freshly built app has `app.dictation.auto is False` and the live transcriber's `.language == "fi"`.
  - `test_reload_honours_auto_choice` — set `app.dictation.auto = True`, call `app._reload_model("small")` synchronously, assert the recorded Whisper ctor kwargs `language is None`; the existing `test_reload_passes_finnish_pin` must keep passing unchanged (default path).

- [ ] **Step 2: Run to verify they fail** — Run: `uv run pytest tests/test_menubar_2.py -v -k "auto_detect or honours_auto or stays_pinned"` Expected: FAIL (no `dictation` attribute / kwargs still `fi`).

- [ ] **Step 3: Wire the toggle** — menubar: import + two construction lines + menu add + comment trims; model_reload: `constructor_kwargs()` splice as above. No lock changes (toggle owns its locking; reload keeps `_reload_lock`).

- [ ] **Step 4: Run tests to verify they pass** — Run: `uv run pytest tests/test_menubar_2.py -v` Expected: all pass, including the three pre-existing #75 tests unchanged.

- [ ] **Step 5: Line budget + gates** — Run: `wc -l kuiskaus/menubar.py` Expected: ≤ 500. Run all four AGENTS.md gates; Expected: all green (baseline 297 passed / 6 skipped + 7 new tests).

- [ ] **Step 6: Commit** — `git add kuiskaus/menubar.py kuiskaus/model_reload.py tests/test_menubar_2.py tests/support_menubar.py && git commit -m "feat(menubar): expose auto-detect language toggle in the menu"`
