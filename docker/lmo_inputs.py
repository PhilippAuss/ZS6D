"""Prepares the inputs of the upstream scripts for LM-O and checks the rendered templates.

  poses    writes ./templates/lmo_poses.npy from the shipped template json
  check    compares the boxes of the rendered masks with the shipped ones
  split    writes one evaluation config per object and mask source (sam = shipped masks,
           gt = BOP visible masks, mask_visib; full = BOP masks of the whole silhouette, mask)
  merge    joins the csv files of one mask source into a BOP result file
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES = os.path.join(CODE, "gts", "template_gts", "linemod_template_gt.json")
TEST = os.path.join(CODE, "gts", "test_gts", "lmo_bop_test_gt_sam.json")
SOURCES = ("sam", "gt", "full")
OBJECTS = [1, 5, 6, 8, 9, 10, 11, 12]
BOP = "/bop/lmo"


def load(path):
    with open(path) as f:
        return json.load(f)


def save(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)


def poses():
    views = load(TEMPLATES)["1"]
    out = np.tile(np.eye(4), (len(views), 1, 1))
    for i, view in enumerate(views):
        out[i, :3, :3] = view["cam_R_m2c"]
        out[i, :3, 3] = view["cam_t_m2c"]
    np.save("./templates/lmo_poses.npy", out)
    print("[poses]", out.shape)


def check():
    shipped = load(TEMPLATES)
    for obj in OBJECTS:
        diffs = []
        for i, view in enumerate(shipped[str(obj)]):
            mask = cv2.imread(f"./templates/lmo/obj_{obj}/mask_{i:06d}.png", cv2.IMREAD_GRAYSCALE)
            diffs.append(np.abs(np.array(cv2.boundingRect(mask)) - view["bbox_obj"]).max())
        diffs = np.array(diffs)
        print(f"[check] obj {obj}: {len(diffs)} views, box difference median {np.median(diffs):.0f} px, "
              f"max {diffs.max()} px, within 2 px {np.mean(diffs <= 2):.3f}")


def encode(mask):
    """Uncompressed column-major run lengths, starting with the zeros, as img_utils.rle_to_mask expects."""
    flat = np.concatenate([[0], (mask > 0).ravel(order="F").astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(flat))
    size = mask.size
    counts = np.diff(np.concatenate([[0], edges, [size]] if edges[-1] != size else [[0], edges]))
    return {"counts": counts.tolist(), "size": list(mask.shape)}


def decode(rle):
    values = np.arange(len(rle["counts"])) % 2
    return np.repeat(values, rle["counts"]).reshape(rle["size"], order="F")


def split():
    labels = load(TEST)
    scene_gt = load(f"{BOP}/test/000002/scene_gt.json")
    parts = {(source, obj): {} for source in SOURCES for obj in OBJECTS}
    ious, missing = [], 0
    for image, instances in labels.items():
        index = {gt["obj_id"]: i for i, gt in enumerate(scene_gt[image])}
        for label in instances:
            obj = label["obj_id"]
            # The upstream script takes the scene from the key; the shipped LM-O keys hold only the image number.
            key = f"000002_{image}"
            parts["sam", obj][key] = [label]
            name = f"{int(image):06d}_{index[obj]:06d}.png"
            visible = cv2.imread(f"{BOP}/test/000002/mask_visib/{name}", 0)
            whole = cv2.imread(f"{BOP}/test/000002/mask/{name}", 0)
            for source, mask in (("gt", visible), ("full", whole)):
                parts[source, obj][key] = [dict(label, mask_sam=encode(mask) if mask.any() else None)]
            if label.get("mask_sam") and visible.any():
                sam = decode(label["mask_sam"]) > 0
                ious.append(np.sum(sam & (visible > 0)) / np.sum(sam | (visible > 0)))
            else:
                missing += 1
    templates = load("./templates/lmo_desc/lmo_template_gt.json")
    for (source, obj), images in parts.items():
        base = f"./inputs/{source}_{obj}"
        save(images, f"{base}_test.json")
        save({str(obj): templates[str(obj)]}, f"{base}_templates.json")
        config = load(os.path.join(CODE, "zs6d_configs", "bop_eval_configs", "cfg_lmo_inference_bop.json"))
        config.update(templates_gt_path=f"{base}_templates.json", gt_path=f"{base}_test.json", dataset_path=BOP,
                      results_file=f"{source}_{obj}.csv", debug_imgs=0,
                      norm_factor_path="./templates/lmo_desc/models_xyz/norm_factor.json")
        save(config, f"{base}_cfg.json")
    ious = np.array(ious)
    print(f"[split] {sum(len(p) for (s, _), p in parts.items() if s == 'sam')} instances; shipped masks against the "
          f"visible ground truth: {missing} missing, IoU mean {ious.mean():.3f}, median {np.median(ious):.3f}, "
          f"IoU > 0.5: {np.mean(ious > 0.5):.3f}")


def merge(source):
    rows = []
    for obj in OBJECTS:
        with open(f"./results/{source}_{obj}.csv") as f:
            rows += list(csv.reader(f))[1:]
    seconds = [float(r[6]) for r in rows]
    path = f"./results/zs6d{source}_lmo-test.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene_id", "im_id", "obj_id", "score", "R", "t", "time"])
        # BOP wants one time per image; upstream writes one per instance: -1 = not given.
        writer.writerows([int(r[0]), int(r[1]), int(r[2]), *r[3:6], -1] for r in rows)
    zero = sum(1 for r in rows if not np.any(np.array(r[5].split(), dtype=float)))
    print(f"[merge] {path}: {len(rows)} poses, {zero} without a translation, median {np.median(seconds):.2f} s per instance")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["poses", "check", "split", "merge"])
    parser.add_argument("source", nargs="?", default="sam", choices=SOURCES)
    args = parser.parse_args()
    if args.step == "merge":
        merge(args.source)
    else:
        {"poses": poses, "check": check, "split": split}[args.step]()


if __name__ == "__main__":
    main()
