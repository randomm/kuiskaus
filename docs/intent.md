# Intent

## Purpose
Push-to-talk menu-bar dictation for Apple Silicon Macs: hotkey → record →
transcribe locally → paste text. Fast, private, offline after setup.

## Principles
- 100% local inference; audio never leaves the machine (user audio is
  private meeting material — a hard privacy line).
- No LLM post-processing: direct model output, cleaned only by
  deterministic rules.
- Minimalist engineering (AGENTS.md): every line is a liability; no
  speculative features.
- Empirical evaluation on the user's own audio before adopting any
  model; pinned repo + revision for every model.

## Never
- No cloud STT calls, no telemetry, no Intel/x86 compatibility code.
- No unpinned model downloads on the transcribe hot path.

## Ask first
- README / AGENTS.md / gate edits (owner-reserved).
- Publishing anything to Hugging Face or any external service.
- New heavy dependencies (e.g. mlx-audio) require owner approval.

Last-confirmed: 2026-12-10 (owner approved Finnish quality design)
