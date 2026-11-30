"""Audited SmolVLA BC data contract for subtask 2 (solution prep), shards ``solution_prep_shards_v1``.

Mirrors ``chemlab_rl.vial_vla_data`` for a different task and data layout:

* Input is the shard DIRECTORY (``manifest.json`` + ``shards/demo_XXX.hdf5``, one demo each).
  Every shard's sha256 is checked against the manifest; the dataset identity
  (``dataset_sha256``) is the sha256 of ``manifest.json``, which pins every shard.
* Policy state (15): the measured joints/grippers ``obs/proprio`` (14, grippers in 0-255
  command units) plus the measured plunger stroke (``obs/lowdim[14]``). Hidden simulator
  state (``physics/*``, liquid volumes, grain masses, the expert's looks) is never an input.
* Actions (17): 14 joint/gripper position targets + the shake command (amplitude rad,
  frequency Hz, axis deg), executed at 10 Hz (``SolutionPrepEnv.step``).
* Cameras (4): ``top1``, ``left_wrist``, ``right_wrist`` (64x64) and ``inspect`` (96x160 crop
  of the fixed inspection camera).
* Episodes end on their only terminal step (success); the whole episode is retained.
* Default split: one held-out demo per syringe size (the highest-index one), the rest train.
  The 2 mL syringe and solid 5 are held out of COLLECTION entirely (never in these shards).
"""
from __future__ import annotations

import bisect
import json
import os
from pathlib import Path

import h5py
import numpy as np

from chemlab_rl.vla_bc import (
    ACTION_KEY, STATE_KEY, LEROBOT_VERSION, PRETRAINED_MODEL, PRETRAINED_REVISION, _tensor_stats, file_sha256,
)

TASK_ID = "solution_prep_v1"
SHARD_SCHEMA = "solution_prep_shards_v1"
SCHEMA = "solution_prep_v3"
STATE_DIM, ACTION_DIM = 15, 17
CONTROL_HZ = 10.0
CAMERAS = {
    "top1": "observation.images.camera1",
    "left_wrist": "observation.images.camera2",
    "right_wrist": "observation.images.camera3",
    "inspect": "observation.images.camera4",
}
IMAGE_SHAPES = {"top1": (64, 64, 3), "left_wrist": (64, 64, 3), "right_wrist": (64, 64, 3), "inspect": (96, 160, 3)}
STATE_FEATURES = [*[f"left_joint_{i}" for i in range(6)], "left_gripper_0_255",
                  *[f"right_joint_{i}" for i in range(6)], "right_gripper_0_255", "plunger_stroke_m"]
ACTION_FEATURES = [*[f"left_joint_{i}" for i in range(6)], "left_gripper_cmd",
                   *[f"right_joint_{i}" for i in range(6)], "right_gripper_cmd",
                   "shake_amplitude_rad", "shake_frequency_hz", "shake_axis_deg"]
ACTION_SEMANTICS = "joint_position_radians_gripper_0_255_shake_rad_hz_deg"
RESULT_SCOPE = "solution_prep_bc_pilot"


def _text(v) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


def observed_state(obs, selection=slice(None)) -> np.ndarray:
    """Allowlisted measured state: proprio (14) + plunger stroke (lowdim[14])."""
    p = np.asarray(obs["proprio"][selection], dtype=np.float32)
    low = np.asarray(obs["lowdim"][selection], dtype=np.float32)
    if p.shape[-1] != 14 or low.shape[-1] != 16 or p.shape[:-1] != low.shape[:-1]:
        raise ValueError("Solution actor requires proprio[...,14] and lowdim[...,16]")
    state = np.concatenate([p, low[..., 14:15]], axis=-1)
    if not np.isfinite(state).all():
        raise ValueError("Nonfinite measured solution-prep state")
    return state


def default_split(root: str | Path) -> dict:
    """One held-out demo per syringe size (highest index), the rest train."""
    m = json.loads((Path(root) / "manifest.json").read_text())
    names = [e["episode"] for e in m["episodes"]]
    held = []
    for syr in sorted({e["syringe"] for e in m["episodes"]}):
        held.append(max((e["episode"] for e in m["episodes"] if e["syringe"] == syr), key=lambda n: int(n[5:])))
    return dict(train_episodes=[n for n in names if n not in held], heldout_episodes=sorted(held, key=lambda n: int(n[5:])),
                excluded_episodes=[])


def validate_split(train, heldout, excluded):
    groups = [list(train), list(heldout), list(excluded)]
    if not groups[0] or not groups[1] or any(len(set(g)) != len(g) for g in groups):
        raise ValueError("Need nonempty unique train/heldout episode lists")
    if any(set(groups[i]) & set(groups[j]) for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Episode split overlap is forbidden")
    if not all(isinstance(n, str) and n.startswith("demo_") and n[5:].isdigit() for g in groups for n in g):
        raise ValueError("Episode identifiers must be demo_<integer>")
    return groups


def _validate_stats(statistics):
    for key, dim in ((STATE_KEY, STATE_DIM), (ACTION_KEY, ACTION_DIM)):
        for field in ("mean", "std", "min", "max"):
            v = np.asarray(statistics[key][field], dtype=float)
            if v.shape != (dim,) or not np.isfinite(v).all():
                raise ValueError(f"Invalid solution-prep statistics for {key}/{field}")
            if field == "std" and np.any(v <= 0):
                raise ValueError("Normalization std must be positive")


def manifest_state_contract(manifest: dict) -> tuple[bool, int]:
    expected = dict(manifest_version=1, task_id=TASK_ID, schema_version=SCHEMA, shard_schema=SHARD_SCHEMA,
                    state_dim=STATE_DIM, action_dim=ACTION_DIM, state_features=STATE_FEATURES,
                    action_features=ACTION_FEATURES, camera_mapping=CAMERAS,
                    image_shapes={k: list(v) for k, v in IMAGE_SHAPES.items()},
                    action_semantics=ACTION_SEMANTICS, control_hz=CONTROL_HZ,
                    normalization_fitted_on="train_episodes_only", terminal_handling="whole_episode_single_terminal")
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Solution-prep manifest contract mismatch: {key}")
    if not isinstance(manifest.get("dataset_sha256"), str) or len(manifest["dataset_sha256"]) != 64:
        raise ValueError("Missing solution-prep dataset SHA256")
    train, heldout, _ = validate_split(manifest["train_episodes"], manifest["heldout_episodes"],
                                      manifest["excluded_episodes"])
    lengths, paths = manifest.get("episode_lengths", {}), manifest.get("episode_paths", {})
    if set(lengths) != set(train + heldout) or set(paths) != set(lengths) or any(
            type(n) is not int or n < 2 for n in lengths.values()):
        raise ValueError("Invalid retained solution-prep episode lengths/paths")
    _validate_stats(manifest["statistics"])
    return False, STATE_DIM


def inspect_dataset(root: str | Path, *, train_episodes=None, heldout_episodes=None, excluded_episodes=(),
                    check_hashes: bool = True) -> dict:
    """Validate the shard set against its manifest and every recorded alignment we rely on."""
    root = Path(root)
    m = json.loads((root / "manifest.json").read_text())
    if m.get("schema") != SHARD_SCHEMA or m.get("task_id") != TASK_ID:
        raise ValueError("Not a solution_prep_shards_v1 dataset")
    if train_episodes is None or heldout_episodes is None:
        d = default_split(root)
        train_episodes, heldout_episodes = d["train_episodes"], d["heldout_episodes"]
    train, heldout, excluded = validate_split(train_episodes, heldout_episodes, excluded_episodes)
    entries = {e["episode"]: e for e in m["episodes"]}
    if set(entries) != set(train + heldout + excluded):
        raise ValueError("Every manifest episode must appear in the explicit split")
    held_syr, held_solid = set(m["held_out"]["syringes"]), set(m["held_out"]["solid_ids"])
    rows, fingerprints = [], set()
    import hashlib
    for name in sorted(entries, key=lambda n: int(n[5:])):
        e = entries[name]
        path = root / e["path"]
        if check_hashes and file_sha256(path) != e["sha256"]:
            raise ValueError(f"{name}: shard sha256 differs from the manifest")
        if not e.get("replay", {}).get("passed"):
            raise ValueError(f"{name}: replay gate not passed")
        if e["syringe"] in held_syr or e["solid_id"] in held_solid:
            raise ValueError(f"{name}: held-out syringe/solid in the training shards")
        with h5py.File(path, "r") as f:
            if (_text(f.attrs.get("schema_version")) != SCHEMA or _text(f.attrs.get("shard_schema")) != SHARD_SCHEMA
                    or _text(f.attrs.get("observation_timing")) != "pre_action"
                    or _text(f.attrs.get("action_semantics")) != ACTION_SEMANTICS
                    or float(f.attrs.get("control_hz")) != CONTROL_HZ):
                raise ValueError(f"{name}: shard schema/semantics differ")
            if list(f["data"]) != [name]:
                raise ValueError(f"{name}: shard must hold exactly its own demo")
            g = f["data"][name]
            n = int(g.attrs["num_samples"])
            actions = g["actions"][:]
            state, next_state = observed_state(g["obs"]), observed_state(g["next_obs"])
            dones = g["dones"][:]
            if actions.shape != (n, ACTION_DIM) or state.shape != (n, STATE_DIM) or not np.isfinite(actions).all():
                raise ValueError(f"{name}: invalid action/state dimensions")
            if not dones[-1] or dones[:-1].any() or g.attrs.get("success") != 1:
                raise ValueError(f"{name}: expected a single successful terminal on the last step")
            if not np.array_equal(next_state[:-1], state[1:]):
                raise ValueError(f"{name}: adjacent observation alignment failed")
            for key, shape in IMAGE_SHAPES.items():
                ds = g["obs"][key]
                if ds.shape != (n, *shape) or ds.dtype != np.uint8:
                    raise ValueError(f"{name}: invalid RGB camera {key}")
            if int(g.attrs["physics_checks"]) < n * int(g.attrs["physics_steps_per_action"]):
                raise ValueError(f"{name}: incomplete physics substep validation")
            sd = g["subgoal_dones"][:] > 0.5
            if not sd[-1].all() or np.any(sd[:-1] & ~sd[1:]):
                raise ValueError(f"{name}: subgoal bits not latched")
            fp = hashlib.sha256(actions.tobytes() + state.tobytes()).hexdigest()
            if fp in fingerprints:
                raise ValueError(f"{name}: duplicate action/state trajectory")
            fingerprints.add(fp)
            rows.append(dict(name=name, samples=n, syringe=e["syringe"], solid_id=e["solid_id"],
                             solid_g=e["solid_g"], seed=e["seed"], shake_steps=int((actions[:, 14] > 0).sum()),
                             action_state_sha256=fp, path=e["path"],
                             split="train" if name in train else "heldout" if name in heldout else "excluded"))
    return dict(task_id=TASK_ID, episodes=rows, dataset_sha256=file_sha256(root / "manifest.json"),
                observation_alignment="obs[t] -> actions[t] -> next_obs[t] (proprio/lowdim checked)",
                held_out_of_collection=m["held_out"],
                generalization_scope="trajectory hold-out within the training distribution (syringe 1/3/5 mL, "
                                     "solids 0-4); 2 mL and solid 5 are untouched for evaluation")


def prepare_manifest(root: str | Path, output_dir: str | Path, *, train_episodes=None, heldout_episodes=None,
                     excluded_episodes=()) -> dict:
    root = Path(root)
    if train_episodes is None or heldout_episodes is None:
        d = default_split(root)
        train_episodes, heldout_episodes = d["train_episodes"], d["heldout_episodes"]
    train, heldout, excluded = validate_split(train_episodes, heldout_episodes, excluded_episodes)
    audit = inspect_dataset(root, train_episodes=train, heldout_episodes=heldout, excluded_episodes=excluded)
    kept = [r for r in audit["episodes"] if r["split"] != "excluded"]
    lengths = {r["name"]: r["samples"] for r in kept}
    paths = {r["name"]: r["path"] for r in kept}
    channels = {STATE_KEY: [], ACTION_KEY: []}
    for name in train:
        with h5py.File(root / paths[name], "r") as f:
            g = f["data"][name]
            channels[STATE_KEY].append(observed_state(g["obs"]))
            channels[ACTION_KEY].append(g["actions"][:])
    statistics = {}
    for key, values in channels.items():
        a = np.concatenate(values).astype(np.float64)
        statistics[key] = dict(mean=a.mean(0).tolist(), std=np.maximum(a.std(0), 1e-6).tolist(),
                               min=a.min(0).tolist(), max=a.max(0).tolist(), count=[len(a)])
    with h5py.File(root / paths[train[0]], "r") as f:
        instruction = _text(f["data"][train[0]].attrs["instruction"])
    manifest = dict(manifest_version=1, task_id=TASK_ID, schema_version=SCHEMA, shard_schema=SHARD_SCHEMA,
                    use=RESULT_SCOPE, dataset_sha256=audit["dataset_sha256"], dataset_root=str(root),
                    train_episodes=train, heldout_episodes=heldout, excluded_episodes=excluded,
                    episode_lengths=lengths, episode_paths=paths,
                    terminal_handling="whole_episode_single_terminal",
                    state_dim=STATE_DIM, action_dim=ACTION_DIM, state_features=STATE_FEATURES,
                    action_features=ACTION_FEATURES, camera_mapping=CAMERAS,
                    image_shapes={k: list(v) for k, v in IMAGE_SHAPES.items()}, instruction=instruction,
                    action_semantics=ACTION_SEMANTICS, control_hz=CONTROL_HZ,
                    normalization_fitted_on="train_episodes_only", statistics=statistics, audit=audit)
    manifest_state_contract(manifest)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, payload in (("data_manifest.json", manifest), ("dataset_audit.json", audit)):
        target = out / name
        if target.exists() and json.loads(target.read_text()) != payload:
            raise ValueError(f"Existing immutable {name} differs; choose a new output directory")
        target.write_text(json.dumps(payload, indent=2) + "\n")
    return manifest


class SolutionHDFDataset:
    """(state, action chunk, 4 images, instruction) samples over the shard set."""

    def __init__(self, root, manifest, episodes, chunk_size=50):
        manifest_state_contract(manifest)
        if chunk_size < 1 or not episodes or len(set(episodes)) != len(episodes) or not set(episodes) <= set(
                manifest["episode_lengths"]):
            raise ValueError("Invalid episode selection/chunk size")
        self.root, self.manifest = Path(root), manifest
        self.episodes, self.chunk_size = list(episodes), chunk_size
        self.lengths = [manifest["episode_lengths"][n] for n in self.episodes]
        self.ends = np.cumsum(self.lengths).tolist()
        self.instruction = manifest["instruction"]
        self._files, self._pid = {}, None

    def __len__(self):
        return self.ends[-1]

    def _group(self, name):
        if self._pid != os.getpid():
            self._files, self._pid = {}, os.getpid()
        if name not in self._files:
            self._files[name] = h5py.File(self.root / self.manifest["episode_paths"][name], "r")
        return self._files[name]["data"][name]

    def __getstate__(self):
        return {**self.__dict__, "_files": {}, "_pid": None}

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        k = bisect.bisect_right(self.ends, index)
        t = index - (self.ends[k - 1] if k else 0)
        g = self._group(self.episodes[k])
        actions = g["actions"][t:min(t + self.chunk_size, self.lengths[k])].astype(np.float32)
        valid = len(actions)
        if valid < self.chunk_size:
            actions = np.concatenate([actions, np.repeat(actions[-1:], self.chunk_size - valid, axis=0)])
        item = {STATE_KEY: observed_state(g["obs"], t), ACTION_KEY: actions,
                "action_is_pad": np.arange(self.chunk_size) >= valid, "task": self.instruction}
        for source, dest in CAMERAS.items():
            item[dest] = g["obs"][source][t].transpose(2, 0, 1).astype(np.float32) / 255
        return item

    def close(self):
        for f in self._files.values():
            f.close()
        self._files = {}


def load_smolvla(manifest, device, pretrained=PRETRAINED_MODEL, revision=None, chunk_size=None, n_action_steps=None):
    """Same pinned strict weight-loading path as the vial BC, with this task's contract."""
    manifest_state_contract(manifest)
    import importlib.metadata
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
    if importlib.metadata.version("lerobot") != LEROBOT_VERSION:
        raise RuntimeError(f"Expected tested lerobot=={LEROBOT_VERSION}")
    local_manifest = Path(pretrained) / "data_manifest.json"
    if local_manifest.is_file() and json.loads(local_manifest.read_text()) != manifest:
        raise ValueError("Checkpoint data contract differs from requested solution-prep manifest")
    if pretrained == PRETRAINED_MODEL and revision is None:
        revision = PRETRAINED_REVISION
    config = SmolVLAConfig.from_pretrained(pretrained, revision=revision)
    config.device = device
    if config.max_state_dim < STATE_DIM or config.max_action_dim < ACTION_DIM:
        raise ValueError("Pretrained padded projections are too small for this contract")
    config.input_features = {STATE_KEY: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
                             **{name: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224))
                                for name in CAMERAS.values()}}
    config.output_features = {ACTION_KEY: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))}
    if chunk_size is not None:
        config.chunk_size = chunk_size
    if n_action_steps is not None:
        config.n_action_steps = n_action_steps
    config.adapt_to_pi_aloha = False
    config.freeze_vision_encoder = True
    config.train_expert_only = True
    config.load_vlm_weights = False
    policy = SmolVLAPolicy.from_pretrained(pretrained, config=config, revision=revision, strict=True)
    policy.to(device=device, dtype=torch.float32)
    pre, post = make_smolvla_pre_post_processors(config, _tensor_stats(manifest["statistics"]))
    return policy, pre, post


def make_inference_batch(observation, instruction):
    """One env observation (``SolutionPrepEnv(images=True, image_size=64).observe()``) -> batch."""
    import torch
    state = observed_state(observation)
    if state.shape != (STATE_DIM,):
        raise ValueError("Expected a single solution-prep observation")
    batch = {STATE_KEY: torch.from_numpy(state.copy()), "task": instruction}
    for source, dest in CAMERAS.items():
        image = np.asarray(observation[source])
        if image.shape != IMAGE_SHAPES[source] or image.dtype != np.uint8:
            raise ValueError(f"Camera {source} must be {IMAGE_SHAPES[source]} RGB uint8")
        batch[dest] = torch.from_numpy(image.transpose(2, 0, 1).copy()).float() / 255
    return batch


class SolutionVLABCPolicy:
    def __init__(self, checkpoint, device="cuda", bf16=True):
        checkpoint = Path(checkpoint)
        self.manifest = json.loads((checkpoint / "data_manifest.json").read_text())
        manifest_state_contract(self.manifest)
        self.policy, self.preprocessor, self.postprocessor = load_smolvla(self.manifest, device, str(checkpoint))
        self.policy.eval()
        self.bf16 = bf16 and device.startswith("cuda")

    def reset(self):
        self.policy.reset()

    def act(self, observation, instruction=None):
        import torch
        instruction = instruction or self.manifest["instruction"]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            action = self.postprocessor(self.policy.select_action(
                self.preprocessor(make_inference_batch(observation, instruction))))
        return action[0].detach().cpu().numpy()
