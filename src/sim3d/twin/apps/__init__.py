"""Behaviour models of apps that run on the twin. Unknown packages get ``GenericApp`` (start, idle)."""
from __future__ import annotations

from sim3d.twin.apps.microscope import MicroscopeApp
from sim3d.twin.apps.probe import ProbeApp

REGISTRY = {
    MicroscopeApp.package: MicroscopeApp,
    ProbeApp.package: ProbeApp,
}

__all__ = ["REGISTRY", "MicroscopeApp", "ProbeApp"]
