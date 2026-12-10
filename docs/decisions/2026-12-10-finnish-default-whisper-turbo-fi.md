# Finnish dictation default: Whisper turbo, fi-pinned

- Date: 2026-12-10
- Question: Which STT configuration should be the Kuiskaus dictation
  default, given the Finnish bake-off?
- Options considered:
  - Keep Parakeet TDT 0.6B v3 as default (status quo)
  - Whisper large-v3-turbo with `language="fi"` pinned (bake-off winner)
  - Canary-1b-v2 q8 via mlx-audio (fastest, garbled content words,
    far-field tail drops, new heavy dependency)
  - moondream/parakeet-ultra (improves on v3 but still trails turbo in
    Finnish)
  - RASMUS/Finnish-ASR-Canary-v2 (rejected in conversion spike: lost
    all punctuation, far-field collapse to "arvoisa puhemies")
- Answer: Whisper large-v3-turbo with `language="fi"` pinned, as the
  startup default; Parakeet stays for English sessions. Increment 1 of
  docs/superpowers/specs/2026-12-10-finnish-dictation-quality-design.md.
- Decided by: owner (2026-12-10, "get these done" after design review)
- Open sub-question: increment 2 (glossary initial_prompt + correction
  table) — owner has not ruled on timing (ship now vs. trial increment 1
  first).
