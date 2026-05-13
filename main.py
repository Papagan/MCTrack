# ------------------------------------------------------------------------
# Copyright (c) 2024 megvii-research. All Rights Reserved.
# ------------------------------------------------------------------------

import json, yaml
import logging
import copy
import argparse
import os
import time
import multiprocessing
import numpy as np
from tqdm import tqdm
from datetime import datetime
from functools import partial
from tracker.base_tracker import Base3DTracker
from dataset.baseversion_dataset import BaseVersionTrackingDataset
from evaluation.static_evaluation.kitti.evaluation_HOTA.scripts.run_kitti import (
    eval_kitti,
)
from evaluation.static_evaluation.nuscenes.eval import eval_nusc
from evaluation.static_evaluation.waymo.eval import eval_waymo
from utils.kitti_utils import save_results_kitti
from utils.nusc_utils import save_results_nuscenes, save_results_nuscenes_for_motion
from utils.waymo_utils.convert_result import save_results_waymo
from tracker.trajectory import (
    enable_noise_recording,
    disable_noise_recording,
    get_and_clear_noise,
    CATEGORY_NAMES,
)


def run(scene_id, scenes_data, cfg, args, tracking_results):
    """
    Info: This function tracks objects in a given scene, processes frame data, and stores tracking results.
    Parameters:
        input:
            scene_id: ID of the scene to process.
            scenes_data: Dictionary with scene data.
            cfg: Configuration settings for tracking.
            args: Additional arguments.
            tracking_results: Dictionary to store results.
        output:
            tracking_results: Updated tracking results for the scene.
    """
    scene_data = scenes_data[scene_id]
    dataset = BaseVersionTrackingDataset(scene_id, scene_data, cfg=cfg)
    tracker = Base3DTracker(cfg=cfg)
    all_trajs = {}

    for index in tqdm(range(len(dataset)), desc=f"Processing {scene_id}"):
        frame_info = dataset[index]
        frame_id = frame_info.frame_id
        cur_sample_token = frame_info.cur_sample_token
        all_traj = tracker.track_single_frame(frame_info)
        result_info = {
            "frame_id": frame_id,
            "cur_sample_token": cur_sample_token,
            "trajs": copy.deepcopy(all_traj),
            "transform_matrix": frame_info.transform_matrix,
        }
        all_trajs[frame_id] = copy.deepcopy(result_info)
    if cfg["TRACKING_MODE"] == "GLOBAL":
        trajs = tracker.post_processing()
        for index in tqdm(
            range(len(dataset)), desc=f"Trajectory Postprocessing {scene_id}"
        ):
            frame_id = dataset[index].frame_id
            for track_id in sorted(list(trajs.keys())):
                for bbox in trajs[track_id].bboxes:
                    if (
                        bbox.frame_id == frame_id
                        and bbox.is_interpolation
                        and track_id not in all_trajs[frame_id]["trajs"].keys()
                    ):
                        all_trajs[frame_id]["trajs"][track_id] = bbox

        for index in tqdm(
            range(len(dataset)), desc=f"Trajectory Postprocessing {scene_id}"
        ):
            frame_id = dataset[index].frame_id
            for track_id in sorted(list(trajs.keys())):
                det_score = 0
                for bbox in trajs[track_id].bboxes:
                    det_score = bbox.det_score
                    break
                if (
                    track_id in all_trajs[frame_id]["trajs"].keys()
                    and det_score <= cfg["THRESHOLD"]["GLOBAL_TRACK_SCORE"]
                ):
                    del all_trajs[frame_id]["trajs"][track_id]

    tracking_results[scene_id] = all_trajs
    tracking_results["_noise_" + scene_id] = get_and_clear_noise()


def _analyze_noise(all_noise_records, save_path):
    """Aggregate noise records across all scenes and write a log file."""
    if not all_noise_records:
        print("[Noise] No noise records collected.")
        return

    # Concatenate into arrays per category
    n_cats = len(CATEGORY_NAMES)
    cat_data = {i: {"pos": [], "yaw": [], "size": [], "vel": []} for i in range(n_cats)}
    for records in all_noise_records:
        for r in records:
            cat, dx, dy, dyaw, dl, dw, dvx, dvy = r
            cat_data[cat]["pos"].append([dx, dy])
            cat_data[cat]["yaw"].append(dyaw)
            cat_data[cat]["size"].append([dl, dw])
            cat_data[cat]["vel"].append([dvx, dvy])

    log_path = os.path.join(save_path, "noise_analysis.log")
    lines = []
    sep = "=" * 72

    lines.append(sep)
    lines.append("MCTrack Kalman Filter Noise Analysis Report")
    lines.append(sep)
    lines.append(f"Total records: {sum(len(cat_data[i]['pos']) for i in range(n_cats))}")
    lines.append("")

    lines.append(f"{'Category':<14} {'Samples':>8} {'Pos std x':>10} {'Pos std y':>10} {'Yaw std':>10} {'Size std l':>10} {'Size std w':>10} {'Vel std x':>10} {'Vel std y':>10}")
    lines.append("-" * 94)

    for i in range(n_cats):
        name = CATEGORY_NAMES[i]
        n = len(cat_data[i]["pos"])
        if n < 2:
            lines.append(f"{name:<14} {n:>8}  {'--':>10} {'--':>10} {'--':>10} {'--':>10} {'--':>10} {'--':>10} {'--':>10}")
            continue
        pos_a = np.array(cat_data[i]["pos"])
        yaw_a = np.array(cat_data[i]["yaw"])
        size_a = np.array(cat_data[i]["size"])
        vel_a = np.array(cat_data[i]["vel"])
        lines.append(
            f"{name:<14} {n:>8} "
            f"{np.std(pos_a[:,0]):10.4f} {np.std(pos_a[:,1]):10.4f} "
            f"{np.std(yaw_a):10.6f} "
            f"{np.std(size_a[:,0]):10.4f} {np.std(size_a[:,1]):10.4f} "
            f"{np.std(vel_a[:,0]):10.4f} {np.std(vel_a[:,1]):10.4f}"
        )

    lines.append("")
    lines.append(sep)
    lines.append("Per-category detailed statistics")
    lines.append(sep)

    for i in range(n_cats):
        name = CATEGORY_NAMES[i]
        n = len(cat_data[i]["pos"])
        if n < 2:
            continue
        pos_a = np.array(cat_data[i]["pos"])
        yaw_a = np.array(cat_data[i]["yaw"])
        size_a = np.array(cat_data[i]["size"])
        vel_a = np.array(cat_data[i]["vel"])
        pos_mean = np.mean(pos_a, axis=0)
        pos_std = np.std(pos_a, axis=0)
        yaw_mean, yaw_std = np.mean(yaw_a), np.std(yaw_a)
        size_mean = np.mean(size_a, axis=0)
        size_std = np.std(size_a, axis=0)
        vel_mean = np.mean(vel_a, axis=0)
        vel_std = np.std(vel_a, axis=0)

        lines.append(f"\n--- {name} (n={n}) ---")
        lines.append(f"  Position noise [dx, dy]:")
        lines.append(f"    mean = [{pos_mean[0]:.4f}, {pos_mean[1]:.4f}] m")
        lines.append(f"    std  = [{pos_std[0]:.4f}, {pos_std[1]:.4f}] m")
        lines.append(f"    Suggested R_pos diag = [{pos_std[0]**2:.4f}, {pos_std[1]**2:.4f}]")
        lines.append(f"  Yaw noise:")
        lines.append(f"    mean = {yaw_mean:.6f} rad")
        lines.append(f"    std  = {yaw_std:.6f} rad")
        lines.append(f"    Suggested R_yaw = {yaw_std**2:.6f}")
        lines.append(f"  Size noise [dl, dw]:")
        lines.append(f"    mean = [{size_mean[0]:.4f}, {size_mean[1]:.4f}] m")
        lines.append(f"    std  = [{size_std[0]:.4f}, {size_std[1]:.4f}] m")
        lines.append(f"    Suggested R_size diag = [{size_std[0]**2:.4f}, {size_std[1]**2:.4f}]")
        lines.append(f"  Velocity noise [dvx, dvy]:")
        lines.append(f"    mean = [{vel_mean[0]:.4f}, {vel_mean[1]:.4f}] m/s")
        lines.append(f"    std  = [{vel_std[0]:.4f}, {vel_std[1]:.4f}] m/s")
        lines.append(f"    Suggested R_vel diag = [{vel_std[0]**2:.4f}, {vel_std[1]**2:.4f}]")

    lines.append("")
    lines.append(sep)
    lines.append("How to use these results")
    lines.append(sep)
    lines.append("The 'Suggested R' values are the measurement noise variances.")
    lines.append("Update config/nuscenes.yaml KALMAN_FILTER_POSE/SIZE/YAW sections:")
    lines.append("  - R matrix diagonals: use the corresponding Suggested R_* values")
    lines.append("  - Larger R = trust measurements less (smoother tracking)")
    lines.append("  - Smaller R = trust measurements more (more responsive)")

    with open(log_path, "w") as f:
        f.write("\n".join(lines))
    print(f"[Noise] Analysis saved to {log_path}")

    # Also print to stdout
    for line in lines:
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MCTrack")
    parser.add_argument(
        "--dataset",
        type=str,
        default="kitti",
        help="Which Dataset: kitti/nuscenes/waymo",
    )
    parser.add_argument("--eval", "-e", action="store_true", help="evaluation")
    parser.add_argument("--load_image", "-lm", action="store_true", help="load_image")
    parser.add_argument("--load_point", "-lp", action="store_true", help="load_point")
    parser.add_argument("--debug", action="store_true", help="debug")
    parser.add_argument("--mode", "-m", action="store_true", help="online or offline")
    parser.add_argument("--process", "-p", type=int, default=1, help="multi-process!")
    args = parser.parse_args()

    if args.dataset == "kitti":
        cfg_path = "./config/kitti.yaml"
    elif args.dataset == "nuscenes":
        cfg_path = "./config/nuscenes.yaml"
    elif args.dataset == "waymo":
        cfg_path = "./config/waymo.yaml"
    if args.mode:
        cfg_path = cfg_path.replace(".yaml", "_offline.yaml")

    cfg = yaml.load(open(cfg_path, "r"), Loader=yaml.Loader)

    save_path = os.path.join(
        os.path.dirname(cfg["SAVE_PATH"]),
        cfg["DATASET"],
        datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    os.makedirs(save_path, exist_ok=True)
    cfg["SAVE_PATH"] = save_path

    start_time = time.time()

    detections_root = os.path.join(
        cfg["DETECTIONS_ROOT"], cfg["DETECTOR"], cfg["SPLIT"] + ".json"
    )
    with open(detections_root, "r", encoding="utf-8") as file:
        print(f"Loading data from {detections_root}...")
        data = json.load(file)
        print("Data loaded successfully.")

    if args.debug:
        if args.dataset == "kitti":
            scene_lists = [str(scene_id).zfill(4) for scene_id in cfg["TRACKING_SEQS"]]
        elif args.dataset == "nuscenes":
            scene_lists = [scene_id for scene_id in data.keys()][:2]
        else:
            scene_lists = [scene_id for scene_id in data.keys()][:2]
    else:
        scene_lists = [scene_id for scene_id in data.keys()]

    enable_noise_recording()

    manager = multiprocessing.Manager()
    tracking_results = manager.dict()
    if args.process > 1:
        pool = multiprocessing.Pool(args.process)
        func = partial(
            run, scenes_data=data, cfg=cfg, args=args, tracking_results=tracking_results
        )
        pool.map(func, scene_lists)
        pool.close()
        pool.join()
    else:
        for scene_id in tqdm(scene_lists, desc="Running scenes"):
            run(scene_id, data, cfg, args, tracking_results)
    tracking_results = dict(tracking_results)

    all_noise = [v for k, v in tracking_results.items() if k.startswith("_noise_")]
    _analyze_noise(all_noise, save_path)

    if args.dataset == "kitti":
        save_results_kitti(tracking_results, cfg)
        if args.eval:
            eval_kitti(cfg)
    if args.dataset == "nuscenes":
        save_results_nuscenes(tracking_results, save_path)
        save_results_nuscenes_for_motion(tracking_results, save_path)
        if args.eval:
            eval_nusc(cfg)
    elif args.dataset == "waymo":
        save_results_waymo(tracking_results, save_path)
        if args.eval:
            eval_waymo(cfg, save_path)

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Elapsed time: {elapsed_time} seconds")
