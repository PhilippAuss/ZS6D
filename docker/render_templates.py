import blenderproc as bproc  # must be the first statement (checked by BlenderProc)
# Renders ZS6D templates of a BOP dataset from the view poses shipped in gts/template_gts.
# Same loader, lights, samples and masks as render_bop_templates.py of haberger/ZS6D_template_rendering.
# Differences: poses come from the shipped json, and all views of an object are key frames of one render call (speed).
import argparse
import json
import os
import time

import bpy
import numpy as np
from mathutils import Matrix
from PIL import Image


def add_lights():
    # The upstream script sets the third light twice; its last position (1, 0, 1) is the effective one.
    for location, energy in (([1, -1, 1], 200), ([-1, -1, -1], 200), ([1, 0, 1], 20)):
        light = bproc.types.Light()
        light.set_type("POINT")
        light.set_location(location)
        light.set_energy(energy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bop", help="folder of the BOP dataset (models/, camera.json)")
    parser.add_argument("--template_gt", help="shipped template json")
    parser.add_argument("--out")
    parser.add_argument("--obj", type=int)
    parser.add_argument("--views", type=int, default=0, help="only the first N views (timing test)")
    parser.add_argument("--denoise", action="store_true", help="BlenderProc's default denoiser, as upstream (slow)")
    parser.add_argument("--warmup", action="store_true")
    args = parser.parse_args()
    bproc.init()
    if args.warmup:
        return

    with open(args.template_gt) as f:
        views = json.load(f)[str(args.obj)]
    if args.views:
        views = views[:args.views]
    # What load_bop_objs and load_bop_intrinsics do, without their run-time installation of bop_toolkit
    # (its current requirements break the numpy of Blender 3.3).
    obj = bproc.loader.load_obj(os.path.join(args.bop, "models", f"obj_{args.obj:06d}.ply"))[0]
    with open(os.path.join(args.bop, "camera.json")) as f:
        cam = json.load(f)
    bproc.camera.set_intrinsics_from_K_matrix(
        [[cam["fx"], 0.0, cam["cx"]], [0.0, cam["fy"], cam["cy"]], [0.0, 0.0, 1.0]], cam["width"], cam["height"])
    obj.set_shading_mode("auto")
    add_lights()
    bproc.camera.add_camera_pose(
        bproc.math.change_source_coordinate_frame_of_transformation_matrix(np.eye(4), ["X", "-Y", "-Z"]))
    bproc.renderer.set_max_amount_of_samples(100)
    # Default is GPU and CPU together: with few CPU cores the CPU share holds every frame back.
    bproc.renderer.set_render_devices(desired_gpu_device_type=["CUDA"])
    for device in bpy.context.preferences.addons["cycles"].preferences.devices:
        device.use = device.type == "CUDA"
    bpy.context.scene.render.use_persistent_data = True
    bproc.renderer.set_cpu_threads(2)
    if not args.denoise:
        # The default denoiser runs on the CPU (2 s of 2.6 s per view); it changes the object pixels by 1/255 on average.
        bproc.renderer.set_denoiser(None)
    bproc.renderer.enable_distance_output(True)

    blender_obj = obj.blender_obj
    blender_obj.rotation_mode = "QUATERNION"
    scale = 0.001  # the BOP models are in mm
    for frame, view in enumerate(views):
        pose = np.eye(4)
        pose[:3, :3] = np.array(view["cam_R_m2c"]).reshape(3, 3) * scale
        pose[:3, 3] = np.array(view["cam_t_m2c"]) / 1000.0
        blender_obj.matrix_world = Matrix(pose.tolist())
        for path in ("location", "rotation_quaternion", "scale"):
            blender_obj.keyframe_insert(data_path=path, frame=frame)
    bpy.context.scene.frame_start = 0
    bpy.context.scene.frame_end = len(views)

    start = time.time()
    data = bproc.renderer.render()
    depths = bproc.postprocessing.dist2depth(data["distance"])
    folder = os.path.join(args.out, f"obj_{args.obj}")
    os.makedirs(folder, exist_ok=True)
    for i, (rgb, depth) in enumerate(zip(data["colors"], depths)):
        mask = np.uint8((depth < 1000) * 255)
        Image.fromarray(mask).save(os.path.join(folder, f"mask_{i:06d}.png"))
        rgb = np.uint8(rgb[..., :3]) * (mask[..., None] > 0)
        Image.fromarray(rgb.astype(np.uint8)).save(os.path.join(folder, f"{i:06d}.png"))
    print(f"[render] obj {args.obj}: {len(depths)} views, mesh scale {scale}, {time.time() - start:.0f} s")


main()
