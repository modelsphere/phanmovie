"""Expose successful checkpoint loads to the resident worker's existing counters."""

from contextvars import ContextVar

load_counts = ContextVar("model_load_counts", default=None)


def record_load(name):
    counts = load_counts.get()
    if counts is not None:
        counts[name] += 1
