import json
import os

import pytest
import torch
from safetensors.torch import load_file

from tt_rad_dino.host.preprocess import batch
from tt_rad_dino._vendor.tt_med_common.metrics import cosine
from tt_rad_dino.reference.rad_dino import (
    NUM_LAYERS,
    WEIGHTS_REPO,
    WEIGHTS_REVISION,
    RadDinoReference,
    load_reference,
    weights_path,
)

from tt_rad_dino.goldens import MANIFEST, tensor_dir  # noqa: E402
from tt_rad_dino.goldens import load as load_golden  # noqa: E402


@pytest.fixture(scope="module")
def pixels(sample_paths):
    return batch(sample_paths)


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_matches_upstream_transformers_dinov2(reference, pixels, attn):
    transformers = pytest.importorskip("transformers")
    upstream = transformers.AutoModel.from_pretrained(
        WEIGHTS_REPO, revision=WEIGHTS_REVISION, attn_implementation=attn, dtype=torch.float32
    ).eval()
    with torch.inference_mode():
        theirs = upstream(pixel_values=pixels).last_hidden_state
        ours = reference(pixels)
    torch.testing.assert_close(ours.cls, theirs[:, 0], rtol=0, atol=1e-4)
    torch.testing.assert_close(ours.patch, theirs[:, 1:], rtol=0, atol=1e-4)


def test_forward_is_bitwise_deterministic(reference, pixels):
    with torch.inference_mode():
        a, b = reference(pixels[:1]), reference(pixels[:1])
    assert torch.equal(a.cls, b.cls) and torch.equal(a.patch, b.patch)


def test_batching_does_not_change_per_image_output(reference, pixels):
    with torch.inference_mode():
        together = reference(pixels).cls
        alone = torch.cat([reference(pixels[i : i + 1]).cls for i in range(len(pixels))])
    assert cosine(together, alone).min() > 1 - 1e-7


def test_capture_exposes_every_stage_and_matches_outputs(reference, pixels):
    with torch.inference_mode():
        out = reference(pixels[:1], capture=True)
    expected = ["input", "patch_embed", "embeddings"]
    for i in range(NUM_LAYERS):
        expected += [f"block{i:02d}.attn", f"block{i:02d}.mlp", f"block{i:02d}"]
    expected.append("final_norm")
    assert list(out.stages) == expected
    assert torch.equal(out.stages["final_norm"][:, 0], out.cls)


def test_loader_rejects_a_checkpoint_missing_a_tensor(tmp_path):
    from safetensors.torch import save_file

    state = load_file(str(weights_path()))
    del state["encoder.layer.7.mlp.fc1.weight"]
    save_file(state, str(tmp_path / "broken.safetensors"))
    with pytest.raises(KeyError):
        load_reference(path=tmp_path / "broken.safetensors")


def test_wrong_input_size_is_rejected():
    with pytest.raises(ValueError):
        RadDinoReference()(torch.zeros(1, 3, 224, 224))


def test_matches_committed_goldens(reference):
    """Each golden file matches the sha256 the manifest records (goldens.load), has the manifest's shapes, and running
    the reference again on its stored input reproduces every stored stage (cosine > 1 - 1e-6). Skipped when the
    tensors are absent, and a failure when RAD_DINO_DATA or RAD_DINO_GOLDENS names a directory that lacks them."""
    manifest = json.loads(MANIFEST.read_text())
    for sample in manifest["samples"]:
        path = tensor_dir() / sample["file"]
        if not path.exists():
            msg = f"{path} missing; run code/scripts/make_goldens.py"
            if os.environ.get("RAD_DINO_DATA") or os.environ.get("RAD_DINO_GOLDENS"):
                pytest.fail(msg)
            pytest.skip(msg)
        stored = load_golden(sample["name"])
        with torch.inference_mode():
            fresh = reference(stored["input"], capture=True).stages
        for name, meta in sample["tensors"].items():
            assert list(stored[name].shape) == meta["shape"], name
            assert cosine(fresh[name].flatten(), stored[name].flatten()).item() > 1 - 1e-6, name
