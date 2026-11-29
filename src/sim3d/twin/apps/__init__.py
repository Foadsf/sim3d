"""Behaviour models of apps that run on the twin. Unknown packages get ``GenericApp`` (start, idle).

Other projects add models without changing sim3d through the ``sim3d.twin.apps`` entry-point group:
each entry's name is the Android package and its value a ``VirtualApp`` subclass, e.g. in pyproject.toml

    [project.entry-points."sim3d.twin.apps"]
    "io.github.foadsf.scan3d" = "scan3d.twin_app:ScanApp"

Built-in models win over plugins with the same package; a plugin that fails to import is logged and skipped.
"""
from __future__ import annotations

import logging
from importlib.metadata import entry_points

from sim3d.twin.apps.microscope import MicroscopeApp
from sim3d.twin.apps.probe import ProbeApp

ENTRY_POINT_GROUP = "sim3d.twin.apps"
BUILTIN = {
    MicroscopeApp.package: MicroscopeApp,
    ProbeApp.package: ProbeApp,
}
PLUGIN_ERRORS: dict[str, str] = {}


def load_plugins() -> dict[str, type]:
    """Plugin models from installed distributions (entry-point name = package)."""
    from sim3d.twin.device import VirtualApp

    found: dict[str, type] = {}
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        try:
            cls = ep.load()
        except Exception as e:  # a broken plugin must not take the twin down
            PLUGIN_ERRORS[ep.name] = f"{type(e).__name__}: {e}"
            logging.getLogger(__name__).warning("twin app plugin %s failed to load: %s", ep.name, e)
            continue
        if not (isinstance(cls, type) and issubclass(cls, VirtualApp)):
            PLUGIN_ERRORS[ep.name] = f"{ep.value} is not a VirtualApp subclass"
            continue
        found[ep.name] = cls
    return found


REGISTRY = {**load_plugins(), **BUILTIN}

__all__ = ["REGISTRY", "BUILTIN", "ENTRY_POINT_GROUP", "PLUGIN_ERRORS", "MicroscopeApp", "ProbeApp", "load_plugins"]
