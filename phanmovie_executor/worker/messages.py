"""Picklable control messages passed between the Flask parent and one-shot
CLI child processes.

Dataclasses here must stay torch-free so the parent (which never imports
torch) can unpickle them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class JobMessage:
    """One generation request, fully self-contained."""

    job_id: str
    workflow_name: str
    parameters: dict[str, Any]  # JSON-friendly; CLI runner maps it to flags
    output_dir: str             # absolute path to job's output dir
    work_dir: str               # absolute path to job's scratch dir
