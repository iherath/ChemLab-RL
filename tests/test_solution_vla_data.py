"""BC data contract for the subtask-2 shard set (data/teleop/solution_prep_v1)."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from chemlab_rl import solution_vla_data as V

ROOT = Path(__file__).resolve().parents[1] / "data/teleop/solution_prep_v1"
pytestmark = pytest.mark.skipif(not (ROOT / "manifest.json").exists(), reason="pilot shards not present")


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    return V.prepare_manifest(ROOT, tmp_path_factory.mktemp("bc"))


def test_default_split_holds_out_one_demo_per_syringe():
    split = V.default_split(ROOT)
    m = json.loads((ROOT / "manifest.json").read_text())
    syr = {e["episode"]: e["syringe"] for e in m["episodes"]}
    assert sorted(syr[n] for n in split["heldout_episodes"]) == sorted(set(syr.values()))
    assert set(split["train_episodes"]) | set(split["heldout_episodes"]) == set(syr)


def test_manifest_contract_and_statistics(manifest):
    assert V.manifest_state_contract(manifest) == (False, 15)
    s = manifest["statistics"]
    assert len(s["observation.state"]["mean"]) == 15 and len(s["action"]["mean"]) == 17
    assert manifest["camera_mapping"]["inspect"] == "observation.images.camera4"
    # the shake command is part of the action and actually used in the data
    assert s["action"]["max"][14] > 0.05 and s["action"]["max"][15] >= 2.0
    assert all(r["split"] in ("train", "heldout") for r in manifest["audit"]["episodes"])


def test_dataset_items_have_the_policy_shapes(manifest):
    ds = V.SolutionHDFDataset(ROOT, manifest, manifest["train_episodes"][:2], chunk_size=50)
    try:
        item = ds[0]
        assert item["observation.state"].shape == (15,)
        assert item["action"].shape == (50, 17) and not item["action_is_pad"].any()
        assert item["observation.images.camera1"].shape == (3, 64, 64)
        assert item["observation.images.camera4"].shape == (3, 96, 160)
        assert 0.0 <= item["observation.images.camera4"].min() and item["observation.images.camera4"].max() <= 1.0
        last = ds[ds.lengths[0] - 1]                      # final step of episode 0: padded chunk
        assert last["action_is_pad"].sum() == 49
        assert np.array_equal(last["action"][1], last["action"][0])
        assert item["task"] == manifest["instruction"]
    finally:
        ds.close()


def test_tampered_shard_is_rejected(tmp_path):
    m = json.loads((ROOT / "manifest.json").read_text())
    (tmp_path / "shards").mkdir()
    keep = m["episodes"][:3]
    for e in keep:
        (tmp_path / e["path"]).symlink_to(ROOT / e["path"])
    keep[0] = dict(keep[0], sha256="0" * 64)
    (tmp_path / "manifest.json").write_text(json.dumps(dict(m, episodes=keep)))
    with pytest.raises(ValueError, match="sha256"):
        V.inspect_dataset(tmp_path, train_episodes=[e["episode"] for e in keep[1:]],
                          heldout_episodes=[keep[0]["episode"]])


def test_live_env_observation_matches_the_dataset_format(manifest):
    from chemlab_rl.solution_env import SolutionPrepEnv
    env = SolutionPrepEnv(images=True, image_size=64)
    obs, _ = env.reset(seed=0)
    batch = V.make_inference_batch(obs, manifest["instruction"])
    assert batch["observation.state"].shape == (15,)
    for name in manifest["camera_mapping"].values():
        assert name in batch
    assert tuple(batch["observation.images.camera4"].shape) == (3, 96, 160)


def test_trainer_prepare_only(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_solution", Path(__file__).resolve().parents[1]
                                                  / "scripts/train_solution_vla_bc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(["--dataset", str(ROOT), "--output", str(tmp_path / "run"), "--prepare-only"])
    m = json.loads((tmp_path / "run/data_manifest.json").read_text())
    assert m["state_dim"] == 15 and m["action_dim"] == 17 and len(m["heldout_episodes"]) == 3
