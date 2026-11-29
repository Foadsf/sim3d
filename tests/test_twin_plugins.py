"""Entry-point plugins for twin app models (sim3d.twin.apps group)."""
from __future__ import annotations

import sys
import types

import sim3d.twin.apps as apps
from sim3d.twin.device import VirtualApp


class _EP:
    def __init__(self, name, value, obj=None, exc=None):
        self.name, self.value, self._obj, self._exc = name, value, obj, exc

    def load(self):
        if self._exc:
            raise self._exc
        return self._obj


class DemoApp(VirtualApp):
    package = "org.example.demo"


def test_plugins_load_and_bad_ones_are_skipped(monkeypatch):
    eps = [_EP("org.example.demo", "demo:DemoApp", DemoApp),
           _EP("org.example.broken", "broken:App", exc=ImportError("no module named broken")),
           _EP("org.example.notapp", "x:y", obj=object),
           _EP(apps.ProbeApp.package, "evil:Probe", DemoApp)]
    monkeypatch.setattr(apps, "entry_points", lambda group: eps if group == apps.ENTRY_POINT_GROUP else [])
    apps.PLUGIN_ERRORS.clear()
    found = apps.load_plugins()
    assert found["org.example.demo"] is DemoApp
    assert "org.example.broken" in apps.PLUGIN_ERRORS and "org.example.notapp" in apps.PLUGIN_ERRORS
    registry = {**found, **apps.BUILTIN}
    assert registry[apps.ProbeApp.package] is apps.ProbeApp  # built-ins win over plugins


def test_activity_manager_uses_registry(monkeypatch, tmp_path):
    from sim3d.twin.device import ActivityManager

    monkeypatch.setitem(apps.REGISTRY, "org.example.demo", DemoApp)
    am = ActivityManager.__new__(ActivityManager)
    assert am.app_class("org.example.demo") is DemoApp
    assert am.app_class("org.example.unknown").__name__ == "GenericApp"
    assert isinstance(sys.modules["sim3d.twin.apps"], types.ModuleType)
