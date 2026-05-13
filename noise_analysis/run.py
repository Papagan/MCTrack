# ------------------------------------------------------------------------
# Copyright (c) 2024 megvii-research. All Rights Reserved.
# ------------------------------------------------------------------------
"""Noise analysis runner: runs tracking and collects KF noise residuals.

Usage:
    python noise_analysis/run.py --dataset nuscenes -e -p 4 --output noise_results/
"""

import argparse
import os
import sys
import yaml
import json
import copy
import time
import multiprocessing
from datetime import datetime
from functools import partial
from tqdm import tqdm

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset.baseversion_dataset import BaseVersionTrackingDataset
from evaluation.static_evaluation.nuscenes.eval import eval_nusc
from utils.nusc_utils import save_results_nuscenes, save_results_nuscenes_for_motion
from noise_analysis.collector import NoiseCollector

# ---- Patch Trajectory to collect noise ----
import tracker.trajectory as traj_mod


# Save original update method
_original_traj_update = traj_mod.Trajectory.update
_original_traj_init = traj_mod.Trajectory.__init__

_NOISE_COLLECTOR = None


def set_noise_collector(collector):
    global _NOISE_COLLECTOR
    _NOISE_COLLECTOR = collector


def _patched_update(self, bbox, matched_score):
    """Patched Trajectory.update that records noise residuals."""
    # Compute KF innovations BEFORE the kalman update (state is from previous step)
    if _NOISE_COLLECTOR is not None:
        # Pose residual
        pose_pred = self.kalman_filter_pose.f(self.kalman_filter_pose.x)
        pose_hx = self.kalman_filter_pose.h(pose_pred)
        pose_mesure = self.get_measure(bbox, filter_flag="pose")
        if self.kalman_filter_pose.m == 2:
            pose_mesure = pose_mesure[:2]
            pose_hx = pose_hx[:2]
        pose_innov = np.array(pose_mesure) - np.array(pose_hx).flatten()

        # Yaw residual
        yaw_pred = self.kalman_filter_yaw.f(self.kalman_filter_yaw.x)
        yaw_hx = self.kalman_filter_yaw.h(yaw_pred)
        yaw_mesure = self.get_measure(bbox, filter_flag="yaw")
        yaw_innov = np.array(yaw_mesure) - np.array(yaw_hx).flatten()

        # Size residual
        size_pred = self.kalman_filter_size.f(self.kalman_filter_size.x)
        size_hx = self.kalman_filter_size.h(size_pred)
        size_mesure = self.get_measure(bbox, filter_flag="size")
        size_innov = np.array(size_mesure) - np.array(size_hx).flatten()

        # Record
        _NOISE_COLLECTOR.record_residual(
            self.category_num,
            pose_innov[:2],                          # position noise [dx, dy]
            yaw_innov[0] if len(yaw_innov) > 0 else 0,
            size_innov[:2] if len(size_innov) >= 2 else [size_innov[0], size_innov[0]],
            pose_innov[2:4] if len(pose_innov) >= 4 else [0, 0],  # velocity noise
        )

    # Call original update
    result = _original_traj_update(self, bbox, matched_score)

    # Record post-update state for process noise estimation
    if _NOISE_COLLECTOR is not None:
        _NOISE_COLLECTOR.record_process_step(
            self.category_num,
            self.track_id,
            np.array(self.kalman_filter_pose.x).flatten(),
            np.array(self.kalman_filter_yaw.x).flatten(),
            np.array(self.kalman_filter_size.x).flatten(),
        )

    return result


def _install_patch():
    traj_mod.Trajectory.update = _patched_update


def _uninstall_patch():
    traj_mod.Trajectory.update = _original_traj_update


# ---- Tracking runner ----
import numpy as np
from tracker.base_tracker import Base3DTracker


def run(scene_id, scenes_data, cfg, args, tracking_results):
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
        for index in tqdm(range(len(dataset)), desc=f"Trajectory Postprocessing {scene_id}"):
            frame_id = dataset[index].frame_id
            for track_id in sorted(list(trajs.keys())):
                for bbox in trajs[track_id].bboxes:
                    if (bbox.frame_id == frame_id and bbox.is_interpolation
                            and track_id not in all_trajs[frame_id]["trajs"].keys()):
                        all_trajs[frame_id]["trajs"][track_id] = bbox

        for index in tqdm(range(len(dataset)), desc=f"Trajectory Postprocessing {scene_id}"):
            frame_id = dataset[index].frame_id
            for track_id in sorted(list(trajs.keys())):
                det_score = 0
                for bbox in trajs[track_id].bboxes:
                    det_score = bbox.det_score
                    break
                if (track_id in all_trajs[frame_id]["trajs"].keys()
                        and det_score <= cfg["THRESHOLD"]["GLOBAL_TRACK_SCORE"]):
                    del all_trajs[frame_id]["trajs"][track_id]

    tracking_results[scene_id] = all_trajs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MCTrack Noise Analysis")
    parser.add_argument("--dataset", type=str, default="nuscenes", help="Which Dataset")
    parser.add_argument("--eval", "-e", action="store_true", help="Run evaluation after tracking")
    parser.add_argument("--debug", action="store_true", help="Debug mode (2 scenes)")
    parser.add_argument("--mode", "-m", action="store_true", help="Offline mode")
    parser.add_argument("--process", "-p", type=int, default=1, help="Number of processes")
    parser.add_argument("--output", "-o", type=str, default="noise_results", help="Output directory")
    args = parser.parse_args()

    import warnings
    warnings.filterwarnings("ignore")

    # Load config
    if args.dataset == "nuscenes":
        cfg_path = "./config/nuscenes.yaml"
    elif args.dataset == "kitti":
        cfg_path = "./config/kitti.yaml"
    elif args.dataset == "waymo":
        cfg_path = "./config/waymo.yaml"
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    if args.mode:
        cfg_path = cfg_path.replace(".yaml", "_offline.yaml")

    cfg = yaml.load(open(cfg_path, "r"), Loader=yaml.Loader)

    save_path = os.path.join(args.output, cfg["DATASET"], datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(save_path, exist_ok=True)
    cfg["SAVE_PATH"] = save_path

    # Initialize noise collector
    noise_collector = NoiseCollector()
    set_noise_collector(noise_collector)
    _install_patch()

    start_time = time.time()

    # Load data
    detections_root = os.path.join(cfg["DETECTIONS_ROOT"], cfg["DETECTOR"], cfg["SPLIT"] + ".json")
    with open(detections_root, "r", encoding="utf-8") as file:
        print(f"Loading data from {detections_root}...")
        data = json.load(file)
        print("Data loaded successfully.")

    if args.debug:
        scene_lists = [scene_id for scene_id in data.keys()][:2]
    else:
        scene_lists = [scene_id for scene_id in data.keys()]

    print(f"Processing {len(scene_lists)} scenes with noise collection enabled...")

    manager = multiprocessing.Manager()
    tracking_results = manager.dict()
    if args.process > 1:
        pool = multiprocessing.Pool(args.process)
        func = partial(run, scenes_data=data, cfg=cfg, args=args, tracking_results=tracking_results)
        pool.map(func, scene_lists)
        pool.close()
        pool.join()
    else:
        for scene_id in tqdm(scene_lists, desc="Running scenes"):
            run(scene_id, data, cfg, args, tracking_results)
    tracking_results = dict(tracking_results)

    # Save tracking results
    if args.dataset == "nuscenes":
        save_results_nuscenes(tracking_results, save_path)
        save_results_nuscenes_for_motion(tracking_results, save_path)
        if args.eval:
            eval_nusc(cfg)

    # Save noise data
    noise_path = os.path.join(save_path, "noise_residuals.npz")
    noise_collector.save(noise_path)
    noise_collector.summary()

    _uninstall_patch()

    end_time = time.time()
    print(f"\nTotal elapsed time: {end_time - start_time:.1f} seconds")
    print(f"Tracking results: {save_path}")
    print(f"Noise data: {noise_path}")
    print(f"\nTo analyze noise, run:")
    print(f"  python noise_analysis/analyze.py {noise_path}")
