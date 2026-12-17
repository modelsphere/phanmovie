"""Derive an integer 0..99 progress for a running CLI job from its ``cli.log``.

The executor writes sampling progress to ``<job_id>.cli.log``, including a ``Running denoising loop (N steps`` line before every denoising loop,
tqdm ``i/N [`` updates inside it, and ``Building video decoder`` once decoding
starts. :class:`CliLogProgress` tails that file incrementally and maps those
markers onto a weighted progress value.

Weights (percent): setup 0-5, stage-1 denoise 5-80, stage-2 denoise 80-92,
decode/encode 92-99. 100 is reserved for ``succeeded``.
"""

from __future__ import annotations

import re

SETUP_END = 5.0
STAGE_1_END = 80.0
STAGE_2_END = 92.0
DECODE_END = 99.0

_SPLIT = re.compile(rb"[\r\n]")
_LOOP = re.compile(rb"Running denoising loop \((\d+) steps")
_TQDM = re.compile(rb"(\d+)/(\d+) \[")
_CHUNKS = re.compile(rb"Plan: (\d+) chunks")


class CliLogProgress:
    """Incremental parser; call :meth:`poll` repeatedly, it returns the latest progress."""

    def __init__(self, log_path: str) -> None:
        self._path = log_path
        self._offset = 0
        self._tail = b""
        self._chunks = 1
        self._loops = 0          # denoising loops started so far
        self._steps_total = 0    # steps of the current loop
        self._steps_done = 0
        self._decoding = False
        self._decode_frac = 0.0
        self._setup = 0.0
        self.progress = 0

    def poll(self) -> int:
        try:
            with open(self._path, "rb") as fh:
                fh.seek(self._offset)
                data = fh.read()
        except OSError:
            return self.progress
        if data:
            self._offset += len(data)
            parts = _SPLIT.split(self._tail + data)
            self._tail = parts.pop()  # possibly incomplete; re-read next poll
            for part in parts:
                self._consume(part)
            # tqdm only terminates a line when the *next* update starts, so peek
            # at the tail too (idempotent: it only sets absolute step counts).
            self._consume_tqdm(self._tail)
            self.progress = max(self.progress, self._compute())
        return self.progress

    # ---------- parsing ----------

    def _consume(self, line: bytes) -> None:
        if m := _CHUNKS.search(line):
            self._chunks = max(1, int(m.group(1)))
        elif b"Building text encoder" in line:
            self._setup = max(self._setup, 1.0)
        elif b"Prompt encoding complete" in line:
            self._setup = max(self._setup, 3.0)
        elif m := _LOOP.search(line):
            self._loops += 1
            self._steps_total = int(m.group(1))
            self._steps_done = 0
            self._decoding = False
            self._setup = SETUP_END
        elif b"Building video decoder" in line or b"Decoding video on " in line:
            self._decoding = True
            self._decode_frac = 0.0
        else:
            self._consume_tqdm(line)

    def _consume_tqdm(self, line: bytes) -> None:
        m = _TQDM.search(line)
        if not m:
            return
        done, total = int(m.group(1)), int(m.group(2))
        if total <= 0:
            return
        if self._decoding:
            self._decode_frac = max(self._decode_frac, min(done / total, 1.0))
        elif self._loops and total == self._steps_total:
            self._steps_done = max(self._steps_done, done)

    # ---------- weighting ----------

    def _compute(self) -> int:
        if self._decoding:
            return int(STAGE_2_END + (DECODE_END - STAGE_2_END) * self._decode_frac)
        if not self._loops:
            return int(self._setup)
        # Loops alternate stage 1 / stage 2 per chunk; clamp for unexpected extras.
        chunk, stage = divmod(self._loops - 1, 2)
        frac = self._steps_done / self._steps_total if self._steps_total else 0.0
        span = STAGE_2_END - SETUP_END
        stage_1 = (STAGE_1_END - SETUP_END) / span
        within = frac * stage_1 if stage == 0 else stage_1 + frac * (1 - stage_1)
        overall = (min(chunk, self._chunks - 1) + within) / self._chunks
        return int(SETUP_END + span * overall)
