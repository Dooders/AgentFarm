"""Ensure every benchmark spec references a registered experiment slug."""

from pathlib import Path

import yaml

from benchmarks.core.registry import REGISTRY

SPECS_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "specs"


def test_every_spec_yaml_references_registered_experiment():
    REGISTRY.discover_package("benchmarks.implementations")
    registered = {info.slug for info in REGISTRY.list()}
    spec_files = sorted(SPECS_DIR.glob("*.yaml"))
    assert spec_files, f"No YAML specs found in {SPECS_DIR}"

    unregistered = []
    for spec_path in spec_files:
        data = yaml.safe_load(spec_path.read_text()) or {}
        slug = data.get("experiment")
        if slug not in registered:
            unregistered.append(f"{spec_path.name}: {slug!r}")

    assert not unregistered, (
        "Spec files reference unregistered experiment slugs: " + ", ".join(unregistered)
    )
