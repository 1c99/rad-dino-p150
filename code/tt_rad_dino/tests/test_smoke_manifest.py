"""smoke_test reads the default profile where tt-model writes it: under `container` in tt_kernel_manifest.json (M7)."""

from __future__ import annotations

import json

import pytest

from tt_rad_dino.server.smoke_test import manifest_default_profile


@pytest.mark.parametrize("doc", [{"name": "rad-dino-p150", "container": {"default_profile": "fast"}},
                                 {"default_profile": "fast"}], ids=["nested", "top_level"])
def test_manifest_default_profile_json(tmp_path, doc):
    p = tmp_path / "tt_kernel_manifest.json"
    p.write_text(json.dumps(doc))
    assert manifest_default_profile(p) == "fast"


def test_manifest_default_profile_yaml(tmp_path):
    p = tmp_path / "tt-model.yaml"
    p.write_text('name: x\ndefault_profile: fast\n')
    assert manifest_default_profile(p) == "fast"
