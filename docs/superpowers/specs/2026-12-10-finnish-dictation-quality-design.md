# Finnish dictation quality — design

Date: 2026-12-10. Status: draft, awaiting approval.

## Intent

Kuiskaus dictation in Finnish is noticeably worse than it should be. A
bake-off on the user's own audio (4 meeting-mic clips + 1 far-field,
2026-12-10) showed the current default (Parakeet TDT v3, "Always
parakeet") mangles Finnish content words, while Whisper turbo pinned to
`language="fi"` won decisively (0.4–1.6 s, best far-field, correct
"pull-requesteja"/"lähdekoodi"/"plan driver"). English quality is
fine as-is on Parakeet.

## Constraints

- 100% local, no LLM post-processing (user explicitly likes the clean
  direct output; `postprocessor.clean_with_apfel` stays untouched).
- Apple Silicon only; ~1 s latency budget; 100% offline after setup.
- Minimalist philosophy: no speculative features.
- AGENTS.md quality gates (ruff, ty, tests ≥80%).

## Goals

1. Finnish dictation routes to Whisper turbo with `language="fi"`
   pinned, as the app default.
2. Reproducible model loading: SHA-revision pins + a guard test.
3. Deterministic decoding: the vemoizer-validated single-utterance
   options bundle (no temperature ladder — it was rejected upstream
   as a loop-creator; pinned-language + greedy only).

## Non-goals

- Auto language detection / per-clip LID routing (empirically the
  unpinned auto-detect fallback loop cost 15.7 s on one clip; an
  explicit menu choice is deterministic and zero-cost).
- Canary-1b-v2 / mlx-audio integration (kept as future opt-in fast
  path; needs new dependency + community-port trust review).
- RASMUS Finnish-Canary (rejected in spike: lost all punctuation,
  far-field hallucinated "arvoisa puhemies"; see
  /tmp/kuiskaus-finnish-spike/results3.md).
- English behavior changes (Parakeet stays; Voxtral untouched).
- Parakeet-ultra upgrade (a real improvement but still trails turbo
  in Finnish; revisit separately).

## Approaches considered

A. **Route Finnish → Whisper-turbo-fi via the model menu + revision
   pins + options bundle.** One backend swap, everything else is
   pinning hardening. Chosen: wins the bake-off, ~0 new lines of
   inference logic, matches latency budget.
B. parakeet-ultra as new default. Rejected: better than v3 but still
   behind turbo in Finnish; swap-a-bet risk with less headroom.
C. Canary q8 via mlx-audio as default. Rejected for now: fastest
   (0.2–0.4 s) but garbled content words (pullrikoesteja, lähdekori)
   and far-field tail drops; also a new heavy dependency.

## Design (increment 1 — shippable alone)

1. `whisper_transcriber.py`: add `language: str | None = None`
   constructor arg; pass it through `transcribe()` instead of the
   per-call `language` arg defaulting to auto-detect. Keep the existing
   thresholds. Add `"condition_on_previous_text": False` to
   `mlx_kwargs` (push-to-talk clips are single utterances; the default
   True is a loop risk).
2. `menubar.py` `MODEL_CHOICES`: label the turbo entry as Finnish
   ("Whisper Turbo (suomi, oletus)") and make it the startup default
   in `__init__` (replacing `ParakeetTranscriber()`); Parakeet stays
   for English sessions. New-model default only — behavior change
   lives in two files.
3. Revision pins: `WhisperTranscriber.model_paths` values become
   `(repo, revision)` — turbo pinned to
   `a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb` (vemoizer-validated);
   large-v3 and the small/base/medium repos pinned to current HEAD
   SHAs at implementation time. Pass `revision=` through
   `mlx_whisper.transcribe(path_or_hf_repo=...)`.
4. Guard test: assert every `model_paths` entry carries a 40-hex
   revision (fails if someone reverts to unpinned repo ids).

## Design (increment 2 — optional, opt-in, same PR or follow-up)

Port of the proven zero-LLM quality levers from vemoizer:
glossary `initial_prompt` (comma-joined terms, trailing period,
150-token budget, priority-last) wired into whisper kwargs, and a
deterministic `wrong => right` correction table (stem`*` suffix
re-attach) applied to the final text. Both driven by plain-text
settings files; echo guard drops output that merely echoes the prompt.
Off by default when no files are configured. Decision deferred to the
user at review: ship now, or run increment 1 for a week first.

## Left to the builder

Exact menu label wording; settings-file key names; where correction
logic lives (small pure-function module vs. postprocessor.py addition
— must keep files ≤500 lines); test mocking details.
