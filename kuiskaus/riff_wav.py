"""Explicit RIFF/WAVE container pre-validation for the facade decode path.

Kept out of server.py by the AGENTS.md 500-line cap. stdlib `wave`
trusts declared chunk sizes: an odd data size silently drops the stray
byte (Wave_read.initfp: nframes = chunksize // framesize -> a 200 that
never existed), and an out-of-container declaration makes Chunk.skip /
Chunk.seek raise a bare RuntimeError (wave.py:155) that a request
boundary must never let reach 500. This walk answers those input faults
as errors instead; honest containers pass untouched and are still read
by wave itself (its checks stay the second net).
"""


class RiffContainerError(ValueError):
    """Declared sizes/structure that cannot be true of these bytes."""


def validate_riff_wav(data: bytes) -> None:
    """Walk chunk headers (id 4B + uint32 size, even-padded per RIFF).

    Raises RiffContainerError when (i) the data chunk declares an odd
    byte count, (ii) any declared chunk size extends past the
    remaining container, or (iii) the structure is inconsistent:
    missing RIFF/WAVE magic, an unterminated chunk header, a RIFF
    size beyond the container, or no data chunk at all.
    """
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise RiffContainerError("not a RIFF WAVE container")
    if int.from_bytes(data[4:8], "little") > len(data) - 8:
        raise RiffContainerError("RIFF size exceeds the container")
    pos = 12
    saw_data = False
    while pos < len(data):
        if pos + 8 > len(data):
            raise RiffContainerError("container ends inside a chunk header")
        chunk_id = data[pos : pos + 4]
        size = int.from_bytes(data[pos + 4 : pos + 8], "little")
        if size % 2 and chunk_id == b"data":
            raise RiffContainerError(
                f"WAV data chunk declares an odd byte count ({size})"
            )
        if size + 8 > len(data) - pos:
            raise RiffContainerError(
                f"chunk {chunk_id!r} declares {size} bytes past the container"
            )
        saw_data = saw_data or chunk_id == b"data"
        pos += 8 + size + (size & 1)
    if not saw_data:
        raise RiffContainerError("WAV container has no data chunk")
