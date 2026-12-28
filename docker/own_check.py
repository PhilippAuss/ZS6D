"""Independent MSSD and MSPD recall of a BOP result csv on LM-O (no bop_toolkit code)."""
import csv
import json
import sys

import numpy as np
from plyfile import PlyData

BOP = "/bop/lmo"


def load(path):
    with open(path) as f:
        return json.load(f)


def project(K, pts):
    uv = pts @ K.T
    return uv[:, :2] / uv[:, 2:]


def main():
    info = load(f"{BOP}/models_eval/models_info.json")
    gts = load(f"{BOP}/test/000002/scene_gt.json")
    cams = load(f"{BOP}/test/000002/scene_camera.json")
    with open(sys.argv[1]) as f:
        est = {(int(r["im_id"]), int(r["obj_id"])): r for r in csv.DictReader(f)}
    points, errors = {}, []
    targets = load(f"{BOP}/test_targets_bop19.json")
    for target in targets:
        im, obj = target["im_id"], target["obj_id"]
        if obj not in points:
            v = PlyData.read(f"{BOP}/models_eval/obj_{obj:06d}.ply")["vertex"]
            points[obj] = np.stack([v["x"], v["y"], v["z"]], 1).astype(float)
        row = est.get((im, obj))
        if row is None:
            errors.append((np.inf, np.inf, obj))
            continue
        pts, K = points[obj], np.array(cams[str(im)]["cam_K"]).reshape(3, 3)
        gt = next(g for g in gts[str(im)] if g["obj_id"] == obj)
        Rg, tg = np.array(gt["cam_R_m2c"]).reshape(3, 3), np.array(gt["cam_t_m2c"])
        Re = np.array(row["R"].split(), dtype=float).reshape(3, 3)
        pe = pts @ Re.T + np.array(row["t"].split(), dtype=float)
        syms = [np.eye(4)] + [np.array(s).reshape(4, 4) for s in info[str(obj)].get("symmetries_discrete", [])]
        mssd, mspd = np.inf, np.inf
        with np.errstate(all="ignore"):
            for s in syms:
                pg = (pts @ s[:3, :3].T + s[:3, 3]) @ Rg.T + tg
                mssd = min(mssd, np.linalg.norm(pe - pg, axis=1).max())
                mspd = min(mspd, np.nan_to_num(np.linalg.norm(project(K, pe) - project(K, pg), axis=1), nan=np.inf).max())
        errors.append((mssd / info[str(obj)]["diameter"], mspd, obj))
    e = np.array(errors)
    ar = [np.mean([np.mean(e[:, c] < th) for th in ths]) for c, ths in
          ((0, np.arange(0.05, 0.51, 0.05)), (1, np.arange(5, 51, 5)))]
    print(f"[own check] {sys.argv[1]}: {len(targets)} targets, AR_MSSD {ar[0]:.4f}, AR_MSPD {ar[1]:.4f}")
    for obj in sorted(points):
        sel = e[e[:, 2] == obj]
        print(f"   obj {obj:2d}: n {len(sel):3d}, MSSD < 0.1 d {np.mean(sel[:, 0] < 0.1):.3f}, MSPD < 20 px {np.mean(sel[:, 1] < 20):.3f}")


if __name__ == "__main__":
    main()
