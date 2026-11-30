"""Audit a subtask-2 (solution prep) shard dataset and render an inspection-camera contact sheet.

    .venv-vial/bin/python scripts/audit_solution_dataset.py data/teleop/solution_prep_v1 \
        [--sheet docs/figures/solution_prep_v1_inspect.png]

Per demo: shard sha256 matches the manifest; success; subgoal bits latch in order and never
flip back; final vial 3.0 +- 0.05 mL, spill < 0.05 mL, undissolved < 1 % of the solid; contact
penetration <= 1 mm; physics checks cover every substep; the expert stopped on two clear
camera looks; replay gate passed. Prints a per-demo table and a summary; exits 1 on failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as s:
        for block in iter(lambda: s.read(8 * 1024 ** 2), b""):
            h.update(block)
    return h.hexdigest()


def audit_demo(path: Path, entry: dict) -> tuple[list[str], dict]:
    bad = []
    if sha256(path) != entry["sha256"]:
        bad.append("sha256 mismatch")
    with h5py.File(path, "r") as f:
        name = entry["episode"]
        g = f["data"][name]
        a = g.attrs
        T = int(a["num_samples"])
        lengths = {k: len(g[k]) for k in ("actions", "rewards", "dones", "subgoal_dones", "obs/proprio",
                                           "obs/inspect", "next_obs/proprio", "physics/qpos")}
        if len(set(lengths.values())) != 1 or T not in lengths.values():
            bad.append(f"length mismatch {lengths}")
        sd = g["subgoal_dones"][:] > 0.5
        if not sd[-1].all():
            bad.append("final subgoals not all set")
        if np.any(sd[:-1] & ~sd[1:]):
            bad.append("a subgoal bit flipped back")
        first = [int(np.argmax(sd[:, k])) if sd[:, k].any() else -1 for k in range(4)]
        if first != sorted(first):
            bad.append(f"subgoals latched out of order {first}")
        if not g["dones"][-1] or g["dones"][:-1].any():
            bad.append("done flag not only on the last step")
        vial, spill = float(g["physics/vial_mL"][-1]), float(g["physics/spilled_mL"][-1])
        und = float(g["physics/undissolved_g"][-1])
        if abs(vial - 3.0) > 0.05 or spill > 0.05:
            bad.append(f"liquid out of tolerance (vial {vial:.3f}, spill {spill:.3f})")
        if und > 0.01 * float(a["solid_g"]):
            bad.append(f"undissolved {und:.4f} g")
        pen = float(np.max(g["physics/max_contact_penetration_m"][:]))
        if pen > 0.001:
            bad.append(f"penetration {pen * 1e3:.2f} mm")
        if int(a["physics_checks"]) < T * int(a["physics_steps_per_action"]):
            bad.append("physics checks do not cover every substep")
        looks = json.loads(a["expert_looks"])
        if len(looks) < 2 or not (looks[-1]["clear"] and looks[-2]["clear"]):
            bad.append("expert did not stop on two clear looks")
        if not entry.get("replay", {}).get("passed", False):
            bad.append("replay gate not passed")
        row = dict(name=name, syringe=a["syringe"], solid=int(a["solid_id"]), solid_g=float(a["solid_g"]), T=T,
                   first=first, vial=vial, pen_mm=pen * 1e3, holds=int(a["shake_holds"]),
                   shake_steps=int((g["actions"][:, 14] > 0).sum()), looks=len(looks),
                   backdrop=looks[-1].get("half"), mib=path.stat().st_size / 2 ** 20)
    return bad, row


def contact_sheet(root: Path, entries: list, out: Path, n: int = 6) -> None:
    from PIL import Image
    rows = []
    for e in entries[:n]:
        with h5py.File(root / e["path"], "r") as f:
            g = f["data"][e["episode"]]
            im = g["obs/inspect"]
            at = np.flatnonzero(g["physics/shake_hold"][:] > 0)      # vial at the inspection station
            idx = at[[0, len(at) // 3, 2 * len(at) // 3, -1]] if len(at) else [0, len(im) - 1]
            frames = [im[int(i)] for i in idx]
        rows.append(np.concatenate(frames, axis=1))
    sheet = np.concatenate(rows, axis=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--sheet", type=Path, default=None)
    a = p.parse_args()
    m = json.loads((a.root / "manifest.json").read_text())
    failures, rows = 0, []
    for e in m["episodes"]:
        bad, row = audit_demo(a.root / e["path"], e)
        rows.append(row)
        flag = "OK " if not bad else "BAD"
        failures += bool(bad)
        print(f"{flag} {row['name']} {row['syringe']:>3s} solid {row['solid']} {row['solid_g']:.3f} g  T {row['T']:4d}  "
              f"subgoals@{row['first']}  vial {row['vial']:.3f}  pen {row['pen_mm']:.2f} mm  shake {row['shake_steps']:3d} "
              f"steps  looks {row['looks']:2d} ({row['backdrop']})  {row['mib']:.1f} MiB  {'; '.join(bad)}")
    att = m.get("attempts", [])
    print(f"\n{len(rows)} demos, {failures} failing audit; attempts {len(att)}, "
          f"successes {sum(x['success'] for x in att)}, replay-gated {sum(1 for x in att if x.get('replay'))}")
    for key in ("syringe", "solid", "backdrop"):
        vals = sorted({r[key] for r in rows}, key=str)
        print(f"  by {key}: " + ", ".join(f"{v}: {sum(r[key] == v for r in rows)}" for v in vals))
    if rows:
        print(f"  steps: mean {np.mean([r['T'] for r in rows]):.0f}, range {min(r['T'] for r in rows)}-"
              f"{max(r['T'] for r in rows)}; total size {sum(r['mib'] for r in rows):.0f} MiB")
    if a.sheet:
        contact_sheet(a.root, m["episodes"], a.sheet)
        print(f"  contact sheet: {a.sheet}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
