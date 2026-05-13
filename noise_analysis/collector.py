# ------------------------------------------------------------------------
# Copyright (c) 2024 megvii-research. All Rights Reserved.
# ------------------------------------------------------------------------

import numpy as np
import json
import os

CATEGORY_NAMES = ["car", "pedestrian", "bicycle", "motorcycle", "bus", "trailer", "truck"]


class NoiseCollector:
    """Collects Kalman filter prediction-measurement residuals during tracking.

    Records innovations (z - h(x_pred)) for pose, size, yaw, and velocity
    per category, for later distribution fitting.
    """

    def __init__(self):
        # Residuals per category: {cat_idx -> {"pos": [], "yaw": [], "size": [], "vel": []}}
        self.residuals = {}
        # Process noise samples: step-to-step state changes
        # {cat_idx -> {"pos_step": [(dx, dy), ...], "yaw_step": [dyaw, ...], "size_step": [(dl, dw), ...]}}
        self.process_samples = {}
        for i in range(7):
            self.residuals[i] = {"pos": [], "yaw": [], "size": [], "vel": []}
            self.process_samples[i] = {"pos_step": [], "yaw_step": [], "size_step": []}
        self.last_state = {}  # track_id -> last post-update state dict

    def record_residual(self, category_num, pose_innov, yaw_innov, size_innov, vel_innov):
        """Record measurement residuals for one KF update.

        Args:
            category_num: int, category index (0-6).
            pose_innov: (2,) array, position residual [dx, dy].
            yaw_innov: float, yaw residual.
            size_innov: (2,) array, size residual [dl, dw].
            vel_innov: (2,) array, velocity residual [dvx, dvy].
        """
        self.residuals[category_num]["pos"].append(pose_innov.tolist() if hasattr(pose_innov, 'tolist') else list(pose_innov))
        self.residuals[category_num]["yaw"].append(float(yaw_innov))
        self.residuals[category_num]["size"].append(size_innov.tolist() if hasattr(size_innov, 'tolist') else list(size_innov))
        self.residuals[category_num]["vel"].append(vel_innov.tolist() if hasattr(vel_innov, 'tolist') else list(vel_innov))

    def record_process_step(self, category_num, track_id, cur_state_pos, cur_state_yaw, cur_state_size):
        """Record step-to-step state changes for process noise estimation.

        Args:
            category_num: int, category index.
            track_id: int, unique track identifier.
            cur_state_pos: (4,) array, post-update pose state [x, y, vx, vy].
            cur_state_yaw: (2,) array, post-update yaw state [yaw, vyaw].
            cur_state_size: (4,) array, post-update size state [l, w, vl, vw].
        """
        key = track_id
        if key in self.last_state:
            prev = self.last_state[key]
            dt = 0.5  # nuScenes frame interval
            # Position: (x_cur - x_prev) - vx_prev * dt
            dx_pred = prev["pose"][2] * dt
            dy_pred = prev["pose"][3] * dt
            self.process_samples[category_num]["pos_step"].append([
                (cur_state_pos[0] - prev["pose"][0]) - dx_pred,
                (cur_state_pos[1] - prev["pose"][1]) - dy_pred,
            ])
            # Yaw: (yaw_cur - yaw_prev) - vyaw_prev * dt
            self.process_samples[category_num]["yaw_step"].append(
                float(cur_state_yaw[0] - prev["yaw"][0]) - prev["yaw"][1] * dt
            )
            # Size: (l_cur - l_prev) - vl_prev * dt
            self.process_samples[category_num]["size_step"].append([
                (cur_state_size[0] - prev["size"][0]) - prev["size"][2] * dt,
                (cur_state_size[1] - prev["size"][1]) - prev["size"][3] * dt,
            ])
        self.last_state[key] = {
            "pose": cur_state_pos,
            "yaw": cur_state_yaw,
            "size": cur_state_size,
        }

    def save(self, path):
        """Save collected residuals to a .npz file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {}
        for i in range(7):
            data[f"pos_{i}"] = np.array(self.residuals[i]["pos"])
            data[f"yaw_{i}"] = np.array(self.residuals[i]["yaw"])
            data[f"size_{i}"] = np.array(self.residuals[i]["size"])
            data[f"vel_{i}"] = np.array(self.residuals[i]["vel"])
            data[f"pos_step_{i}"] = np.array(self.process_samples[i]["pos_step"])
            data[f"yaw_step_{i}"] = np.array(self.process_samples[i]["yaw_step"])
            data[f"size_step_{i}"] = np.array(self.process_samples[i]["size_step"])
        np.savez_compressed(path, **data)
        print(f"Noise data saved to {path} ({sum(len(self.residuals[i]['pos']) for i in range(7))} total samples)")

    def load(path):
        """Load residuals from a .npz file. Returns a new NoiseCollector."""
        data = np.load(path, allow_pickle=True)
        c = NoiseCollector()
        for i in range(7):
            c.residuals[i]["pos"] = data[f"pos_{i}"].tolist() if data[f"pos_{i}"].size > 0 else []
            c.residuals[i]["yaw"] = data[f"yaw_{i}"].tolist() if data[f"yaw_{i}"].size > 0 else []
            c.residuals[i]["size"] = data[f"size_{i}"].tolist() if data[f"size_{i}"].size > 0 else []
            c.residuals[i]["vel"] = data[f"vel_{i}"].tolist() if data[f"vel_{i}"].size > 0 else []
            c.process_samples[i]["pos_step"] = data[f"pos_step_{i}"].tolist() if data[f"pos_step_{i}"].size > 0 else []
            c.process_samples[i]["yaw_step"] = data[f"yaw_step_{i}"].tolist() if data[f"yaw_step_{i}"].size > 0 else []
            c.process_samples[i]["size_step"] = data[f"size_step_{i}"].tolist() if data[f"size_step_{i}"].size > 0 else []
        return c

    def summary(self):
        """Print a summary of collected noise statistics."""
        print("\n" + "=" * 70)
        print("Noise Collection Summary")
        print("=" * 70)
        for i in range(7):
            name = CATEGORY_NAMES[i]
            n_pos = len(self.residuals[i]["pos"])
            n_yaw = len(self.residuals[i]["yaw"])
            n_size = len(self.residuals[i]["size"])
            if n_pos == 0:
                continue
            print(f"\n{name} ({n_pos} samples):")
            print(f"  Position noise [dx, dy]: mean={np.mean(self.residuals[i]['pos'], axis=0)}, std={np.std(self.residuals[i]['pos'], axis=0)}")
            if n_yaw > 0:
                print(f"  Yaw noise: mean={np.mean(self.residuals[i]['yaw']):.6f}, std={np.std(self.residuals[i]['yaw']):.6f}")
            print(f"  Size noise [dl, dw]: mean={np.mean(self.residuals[i]['size'], axis=0)}, std={np.std(self.residuals[i]['size'], axis=0)}")
            print(f"  Velocity noise [dvx, dvy]: mean={np.mean(self.residuals[i]['vel'], axis=0)}, std={np.std(self.residuals[i]['vel'], axis=0)}")
