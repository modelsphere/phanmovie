"""Workflow plugins.

Drop a submodule here that defines exactly one ``BaseWorkflow`` subclass and it
gets picked up by :func:`discover_workflows` at server / worker boot.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import pkgutil
from typing import Iterator

from .base import BaseWorkflow

logger = logging.getLogger(__name__)


_SKIP = {"base", "__init__"}


def iter_workflow_modules() -> Iterator[str]:
    """Yield module names (e.g. ``app.workflows.ti2vid_two_stages``) under this package."""
    pkg_name = __name__  # app.workflows
    for mod in pkgutil.iter_modules(__path__):
        if mod.name in _SKIP or mod.name.startswith("_"):
            continue
        yield f"{pkg_name}.{mod.name}"


def discover_workflows() -> dict[str, BaseWorkflow]:
    """Import every ``app.workflows.<x>`` module and instantiate its ``BaseWorkflow`` subclass.

    If a module defines multiple subclasses, all are registered — but ``name``
    collisions raise, so accidental shadowing can't take two pipelines live.
    """
    out: dict[str, BaseWorkflow] = {}
    for modname in iter_workflow_modules():
        module = importlib.import_module(modname)
        for _, klass in inspect.getmembers(module, inspect.isclass):
            if not issubclass(klass, BaseWorkflow) or klass is BaseWorkflow:
                continue
            if klass.__module__ != modname:
                continue  # imported-but-not-defined-here
            instance = klass()
            wf_name = getattr(instance, "name", None)
            if not wf_name or not isinstance(wf_name, str):
                raise TypeError(f"{klass.__name__} must define a string `name`")
            if wf_name in out:
                raise ValueError(
                    f"duplicate workflow name {wf_name!r}: "
                    f"{type(out[wf_name]).__module__} vs {klass.__module__}"
                )
            out[wf_name] = instance
            logger.info("discovered workflow %r from %s", wf_name, modname)
    return out


__all__ = ["BaseWorkflow", "discover_workflows", "iter_workflow_modules"]
