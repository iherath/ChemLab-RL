"""Collect subtask-2 (solution prep) BC demonstrations as Git-sized per-demo HDF5 shards.

    .venv-vial/bin/python scripts/collect_solution_prep.py --n 30 --out data/teleop/solution_prep_v1

Each attempt samples the TRAINING distribution (syringes 1/3/5 mL, solids 0-4, 0.05-0.25 g;
the 2 mL syringe and solid 5 are held out), runs the scripted expert (``run_expert``) with
images on, and keeps the episode only if

* the env reports success (all four VaDar subgoals latched, no audit failure), and
* a REPLAY GATE passes: the recorded actions replayed from the same reset in a fresh env
  reproduce the final state and every subgoal bit exactly.

Layout (mirrors ``vial_hdf_shards_v1``): ``<out>/shards/demo_XXX.hdf5`` (one demo each, under
95 MiB) and ``<out>/manifest.json`` (sizes, sha256, split, collection log). Per demo:

* ``obs/``: pre-action observations: proprio (14), lowdim (16), top1 / left_wrist /
  right_wrist (64x64 RGB), inspect (96x160 RGB crop of the fixed inspection camera).
* ``next_obs/``: proprio and lowdim only (images: ``obs`` of the next row; the very last
  frame is in ``final_obs/``), to stay within GitHub's file limit.
* ``actions`` (T,17): 14 joint/gripper targets + shake command (amplitude rad, Hz, axis deg).
* ``rewards``, ``dones``, ``timeouts``, ``subgoal_dones`` (T,4).
* ``physics/``: qpos, qvel and per-step liquid/grain/shake-hold state (hidden; not inputs).
* attrs: seed, syringe, solid, expert params, skill log, the expert's camera looks (with the
  hidden undissolved fraction, as metadata only), contact audit, shake-hold count.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCHEMA = "solution_prep_shards_v1"
TASK_ID = "solution_prep_v1"
MAX_FILE_BYTES = 95 * 1024 ** 2
TRAIN_SYRINGES = ("1mL", "3mL", "5mL")
TRAIN_SOLIDS = (0, 1, 2, 3, 4)
IMAGE_SIZE = 64
ACTION_SEMANTICS = "joint_position_radians_gripper_0_255_shake_rad_hz_deg"
_ENVS = {}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as s:
        for block in iter(lambda: s.read(8 * 1024 ** 2), b""):
            h.update(block)
    return h.hexdigest()


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def episode_spec(attempt: int, base_seed: int) -> dict:
    rng = np.random.default_rng(base_seed * 100_003 + attempt)
    return dict(attempt=attempt, seed=base_seed + attempt,
                syringe=TRAIN_SYRINGES[attempt % len(TRAIN_SYRINGES)],
                solid_id=int(TRAIN_SOLIDS[(attempt // len(TRAIN_SYRINGES)) % len(TRAIN_SOLIDS)]),
                solid_g=round(float(rng.uniform(0.05, 0.25)), 4))


def _env(images: bool):
    from chemlab_rl.solution_env import SolutionPrepEnv
    if images not in _ENVS:
        _ENVS[images] = SolutionPrepEnv(images=images, image_size=IMAGE_SIZE)
    return _ENVS[images]


def replay_gate(spec: dict, actions: np.ndarray, final_qpos: np.ndarray, dones: np.ndarray) -> dict:
    env = _env(False)
    env.reset(seed=spec["seed"], options=dict(syringe=spec["syringe"], solid_id=spec["solid_id"],
                                              solid_g=spec["solid_g"]))
    for a in actions:
        _, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    dq = float(np.abs(env.data.qpos - final_qpos).max())
    same = bool(np.array_equal(info["subgoal_dones"], dones)) and bool(info["success"])
    return dict(passed=bool(same and dq < 1e-9), max_qpos_diff=dq, success=bool(info["success"]))


def write_shard(path: Path, demo_name: str, spec: dict, result: dict, extra: list, env) -> None:
    import h5py
    from chemlab_rl.solution_env import CONTROL_HZ, SCHEMA_VERSION
    rows = result["rows"]
    T = len(rows)
    with h5py.File(path, "w") as f:
        f.attrs.update(schema_version=SCHEMA_VERSION, shard_schema=SCHEMA, task_id=TASK_ID,
                       observation_timing="pre_action", action_semantics=ACTION_SEMANTICS,
                       control_hz=CONTROL_HZ)
        g = f.create_group("data").create_group(demo_name)
        for key in rows[0][0]:
            arr = np.stack([r[0][key] for r in rows])
            if arr.ndim == 4:
                g.create_dataset(f"obs/{key}", data=arr, chunks=(1, *arr.shape[1:]),
                                 compression="gzip", compression_opts=4)
                g.create_dataset(f"final_obs/{key}", data=rows[-1][2][key][None],
                                 compression="gzip", compression_opts=4)
            else:
                g.create_dataset(f"obs/{key}", data=arr)
                g.create_dataset(f"next_obs/{key}", data=np.stack([r[2][key] for r in rows]))
        g.create_dataset("actions", data=np.stack([r[1] for r in rows]).astype(np.float32))
        g.create_dataset("rewards", data=np.array([r[3] for r in rows], np.float32))
        g.create_dataset("dones", data=np.array([r[4] for r in rows], np.bool_))
        g.create_dataset("timeouts", data=np.array([r[5] for r in rows], np.bool_))
        g.create_dataset("subgoal_dones", data=np.stack([r[6]["subgoal_dones"] for r in rows]))
        g.create_dataset("physics/qpos", data=np.stack([e["qpos"] for e in extra]), compression="gzip")
        g.create_dataset("physics/qvel", data=np.stack([e["qvel"] for e in extra]), compression="gzip")
        series = {
            "vial_mL": lambda i: i["vial_mL"], "syringe_mL": lambda i: i["syringe_mL"],
            "spilled_mL": lambda i: i["spilled_mL"], "undissolved_g": lambda i: i["liquid"]["undissolved_g"],
            "dissolved_g": lambda i: i["liquid"]["dissolved_g"], "homogeneity": lambda i: i["liquid"]["homogeneity"],
            "agitation": lambda i: i["agitation"], "slip_agitation": lambda i: i["slip_agitation"],
            "shake_amp": lambda i: i["shake"]["amp_m"], "shake_hold": lambda i: float(i["shake"]["hold_active"]),
            "max_contact_penetration_m": lambda i: i["max_contact_penetration_m"],
            "grain_projections": lambda i: i["grain_projections"], "thread_turn_deg": lambda i: i["thread_turn_deg"],
        }
        for name, fn in series.items():
            g.create_dataset(f"physics/{name}", data=np.array([fn(r[6]) for r in rows], np.float64))
        info = result["info"]
        g.attrs.update(
            success=1, num_samples=T, seed=spec["seed"], attempt=spec["attempt"], syringe=spec["syringe"],
            solid_id=spec["solid_id"], solid_g=spec["solid_g"], held_out=int(bool(info["held_out"])),
            instruction=info["instruction"], physics_checks=int(env.physics_checks),
            physics_steps_per_action=int(env.n_substeps), shake_holds=int(info["shake"]["holds"]),
            grain_projections=int(info["grain_projections"]),
            final_vial_mL=float(info["vial_mL"]), final_spilled_mL=float(info["spilled_mL"]),
            max_contact_penetration_m=float(info["max_contact_penetration_m"]),
            layout=json.dumps(_jsonable(info["layout"])), expert_params=json.dumps(_jsonable(result["params"])),
            skill_log=json.dumps(_jsonable(result["log"])),
            expert_looks=json.dumps(_jsonable(result["looks"])),
            expert_looks_note="undissolved_frac is hidden simulator state logged for audit; the expert "
                              "stopped on the camera score only",
            physics_audit=json.dumps(_jsonable({"contact_minima_m": env.contact_minima,
                                                "grasp_events": env.grasp_events,
                                                "intentional_contact_tolerance_m": 0.001,
                                                "forbidden_contact_tolerance_m": 0.00005})),
            non_contact_constraints="cap_thread weld (thread engagement); left_shake_hold weld (MuJoCo in-hand "
                                    "slip artifact, active only at the inspection station, counted)",
        )


def attempt(args) -> dict:
    spec, out_dir, base_seed = args
    warnings.filterwarnings("ignore")
    t0 = time.time()
    with contextlib.redirect_stderr(io.StringIO()):
        import chemlab_rl.solution_skills as S
        env = _env(True)
        extra = []
        orig = S.Bridge.step

        def step(self, raw):
            n = len(self.rows)
            try:
                return orig(self, raw)
            finally:                         # also on the final step (the env signals the end by raising)
                if len(self.rows) > n:
                    extra.append(dict(qpos=self.env.data.qpos.copy(), qvel=self.env.data.qvel.copy()))

        S.Bridge.step = step
        try:
            r = S.run_expert(env, seed=spec["seed"], syringe=spec["syringe"], solid_id=spec["solid_id"],
                             solid_g=spec["solid_g"], record=True)
        finally:
            S.Bridge.step = orig
        res = dict(spec=spec, outcome=r["outcome"], success=bool(r["success"]), steps=int(r["steps"]),
                   seconds=0.0, shard=None)
        if r["success"]:
            actions = np.stack([row[1] for row in r["rows"]])
            assert len(extra) == len(r["rows"]), (len(extra), len(r["rows"]))
            gate = replay_gate(spec, actions, extra[-1]["qpos"], r["info"]["subgoal_dones"])
            res["replay"] = gate
            if gate["passed"]:
                tmp = Path(out_dir) / "shards" / f".attempt_{spec['attempt']:04d}.hdf5"
                write_shard(tmp, "demo_PENDING", spec, r, extra, env)
                res["shard"] = str(tmp)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def _finalize(tmp: Path, final: Path, demo_name: str) -> None:
    import h5py
    with h5py.File(tmp, "r+") as f:
        f["data"].move("demo_PENDING", demo_name)
    tmp.rename(final)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "data/teleop/solution_prep_v1")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--max-attempts", type=int, default=None)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = p.parse_args()
    shards = a.out / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    manifest_path = a.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else dict(
        schema=SCHEMA, task_id=TASK_ID, file_byte_limit=MAX_FILE_BYTES, episodes=[], attempts=[],
        held_out=dict(syringes=["2mL"], solid_ids=[5]), image_size=IMAGE_SIZE,
        notes="Training distribution only. Images stored once per step (obs); next_obs holds "
              "proprio/lowdim, final_obs the last image frame.")
    done = {e["attempt"] for e in manifest["episodes"]} | {e["spec"]["attempt"] for e in manifest["attempts"]}
    kept = len(manifest["episodes"])
    start = max(done) + 1 if done else 0
    max_attempts = a.max_attempts or a.n * 3
    jobs = [(episode_spec(k, a.seed), str(a.out), a.seed) for k in range(start, start + max_attempts)]
    print(f"collecting {a.n - kept} more demos ({kept} kept), up to {len(jobs)} attempts, {a.workers} workers",
          flush=True)
    with mp.Pool(a.workers) as pool:
        for res in pool.imap_unordered(attempt, jobs):
            line = (f"attempt {res['spec']['attempt']:3d} {res['spec']['syringe']} solid {res['spec']['solid_id']} "
                    f"{res['spec']['solid_g']:.3f} g: {res['outcome'][:90]} ({res['steps']} steps, {res['seconds']} s)")
            if res.get("replay") is not None:
                line += f" replay {'ok' if res['replay']['passed'] else 'FAILED'}"
            manifest["attempts"].append(_jsonable({k: v for k, v in res.items() if k != "shard"}))
            if res["shard"] and kept < a.n:
                name = f"demo_{kept:03d}"
                final = shards / f"{name}.hdf5"
                _finalize(Path(res["shard"]), final, name)
                size = final.stat().st_size
                if size > MAX_FILE_BYTES:
                    final.unlink()
                    line += f" REJECTED: shard {size / 2**20:.1f} MiB > limit"
                else:
                    manifest["episodes"].append(dict(episode=name, path=f"shards/{name}.hdf5", bytes=size,
                                                     sha256=_sha256(final), split="train", **res["spec"],
                                                     steps=res["steps"], replay=res["replay"]))
                    kept += 1
                    line += f" -> {name} ({size / 2**20:.1f} MiB)"
            elif res["shard"]:
                Path(res["shard"]).unlink(missing_ok=True)
            manifest["episode_count"] = kept
            manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
            print(line, flush=True)
            if kept >= a.n:
                pool.terminate()
                break
    for t in shards.glob(".attempt_*.hdf5"):
        t.unlink()
    n_att = len(manifest["attempts"])
    print(f"kept {kept}/{n_att} attempts ({sum(x['success'] for x in manifest['attempts'])} successes)")


if __name__ == "__main__":
    main()
