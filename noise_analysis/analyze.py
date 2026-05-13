# ------------------------------------------------------------------------
# Copyright (c) 2024 megvii-research. All Rights Reserved.
# ------------------------------------------------------------------------
"""Analyze collected Kalman filter noise residuals.

Fits Gaussian distributions to position, yaw, size, and velocity noise
per category. Generates diagnostic plots and suggests P/Q/R parameters.
"""

import numpy as np
import os
from noise_analysis.collector import NoiseCollector, CATEGORY_NAMES

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    from scipy.stats import norm, multivariate_normal
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def fit_gaussian_1d(samples):
    """Fit a 1D Gaussian. Returns (mean, std)."""
    if len(samples) < 2:
        return 0.0, 1.0
    samples = np.array(samples).flatten()
    return np.mean(samples), np.std(samples)


def fit_gaussian_2d(samples):
    """Fit a 2D Gaussian. Returns (mean, covariance)."""
    if len(samples) < 3:
        return np.zeros(2), np.eye(2)
    samples = np.array(samples)
    if samples.ndim == 1:
        samples = samples.reshape(-1, 2)
    mean = np.mean(samples, axis=0)
    cov = np.cov(samples, rowvar=False)
    cov = cov + 1e-6 * np.eye(2)  # regularize
    return mean, cov


def plot_1d_noise(samples, name, cat_name, unit, save_dir):
    """Plot histogram of 1D noise with fitted Gaussian."""
    if not HAS_MPL or not HAS_SCIPY:
        return
    samples = np.array(samples).flatten()
    if len(samples) < 2:
        return
    mu, sigma = fit_gaussian_1d(samples)
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.hist(samples, bins=80, density=True, alpha=0.6, color="steelblue", edgecolor="white")
    x = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 200)
    ax.plot(x, norm.pdf(x, mu, sigma), "r-", linewidth=2, label=f"$\\mathcal{{N}}(\\mu={mu:.4f}, \\sigma={sigma:.4f})$")
    ax.set_xlabel(f"Noise ({unit})")
    ax.set_ylabel("Density")
    ax.set_title(f"{cat_name} — {name} Noise Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"{cat_name}_{name.replace(' ', '_')}_noise.png"), dpi=150)
    plt.close(fig)


def plot_2d_noise(samples, name, cat_name, unit, save_dir):
    """Plot scatter and marginal histograms of 2D noise with fitted Gaussian."""
    if not HAS_MPL:
        return
    samples = np.array(samples)
    if samples.ndim == 1:
        samples = samples.reshape(-1, 2)
    if len(samples) < 3:
        return
    mean, cov = fit_gaussian_2d(samples)
    mu_x, mu_y = mean
    sig_x, sig_y = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
    rho = cov[0, 1] / (sig_x * sig_y + 1e-10)

    fig = plt.figure(figsize=(10, 8))
    # Main scatter
    ax_main = fig.add_axes([0.1, 0.1, 0.65, 0.65])
    ax_main.scatter(samples[:, 0], samples[:, 1], s=1, alpha=0.3, color="steelblue")
    if HAS_SCIPY and len(samples) > 2:
        from scipy.stats import gaussian_kde
        try:
            xy = np.vstack([samples[:, 0], samples[:, 1]])
            z = gaussian_kde(xy)(xy)
            idx = z.argsort()
            ax_main.scatter(samples[idx, 0], samples[idx, 1], s=1, c=z[idx], alpha=0.5, cmap="Reds")
        except Exception:
            pass
    # 1-sigma ellipse
    from matplotlib.patches import Ellipse
    if rho != 0:
        angle = 0.5 * np.arctan2(2 * cov[0, 1], cov[0, 0] - cov[1, 1])
    else:
        angle = 0
    for n_std in [1, 2]:
        ell = Ellipse(xy=mean, width=2 * n_std * sig_x, height=2 * n_std * sig_y,
                       angle=np.degrees(angle), facecolor="none", edgecolor="red",
                       linewidth=1.5 if n_std == 1 else 1, linestyle="-" if n_std == 1 else "--")
        ax_main.add_patch(ell)
    ax_main.set_xlabel(f"{name} dim 0 ({unit})")
    ax_main.set_ylabel(f"{name} dim 1 ({unit})")
    ax_main.set_title(f"{cat_name} — {name} Noise")
    ax_main.axhline(0, color="gray", linewidth=0.5)
    ax_main.axvline(0, color="gray", linewidth=0.5)

    # Marginal histograms
    ax_top = fig.add_axes([0.1, 0.77, 0.65, 0.15])
    ax_top.hist(samples[:, 0], bins=60, density=True, alpha=0.6, color="steelblue")
    if HAS_SCIPY:
        x_rng = np.linspace(mu_x - 4 * sig_x, mu_x + 4 * sig_x, 200)
        ax_top.plot(x_rng, norm.pdf(x_rng, mu_x, sig_x), "r-", linewidth=1.5)
    ax_top.set_xticks([])
    ax_top.set_ylabel("Density")

    ax_right = fig.add_axes([0.77, 0.1, 0.15, 0.65])
    ax_right.hist(samples[:, 1], bins=60, density=True, alpha=0.6, color="steelblue", orientation="horizontal")
    if HAS_SCIPY:
        y_rng = np.linspace(mu_y - 4 * sig_y, mu_y + 4 * sig_y, 200)
        ax_right.plot(norm.pdf(y_rng, mu_y, sig_y), y_rng, "r-", linewidth=1.5)
    ax_right.set_yticks([])
    ax_right.set_xlabel("Density")

    fig.savefig(os.path.join(save_dir, f"{cat_name}_{name.replace(' ', '_')}_noise.png"), dpi=150)
    plt.close(fig)


def analyze(noise_data_path, save_dir=None):
    """Main analysis entry point.

    Args:
        noise_data_path: path to .npz file from NoiseCollector.save().
        save_dir: directory for output plots and report. Defaults to noise_data_path dir.
    """
    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(noise_data_path), "noise_analysis")
    os.makedirs(save_dir, exist_ok=True)

    print(f"Loading noise data from {noise_data_path}...")
    nc = NoiseCollector.load(noise_data_path)

    report_lines = []
    report_lines.append("# Kalman Filter Noise Analysis Report")
    report_lines.append("")
    report_lines.append("## Measurement Noise (R matrix) — per category")
    report_lines.append("")

    for i in range(7):
        name = CATEGORY_NAMES[i]
        n_pos = len(nc.residuals[i]["pos"])
        if n_pos < 2:
            continue

        report_lines.append(f"### {name} ({n_pos} samples)")
        report_lines.append("")

        # --- Pose noise (2D position) ---
        pos_samples = np.array(nc.residuals[i]["pos"])
        pos_mean, pos_cov = fit_gaussian_2d(pos_samples)
        report_lines.append(f"**Position noise [dx, dy]:**")
        report_lines.append(f"  - mean: {pos_mean}")
        report_lines.append(f"  - std: {np.sqrt(np.diag(pos_cov))}")
        report_lines.append(f"  - covariance: {pos_cov}")
        report_lines.append(f"  - Suggested R_pos: diag({np.diag(pos_cov).tolist()})")
        report_lines.append("")

        # --- Velocity noise (2D) ---
        vel_samples = np.array(nc.residuals[i]["vel"])
        if len(vel_samples) > 2:
            vel_mean, vel_cov = fit_gaussian_2d(vel_samples)
            report_lines.append(f"**Velocity noise [dvx, dvy]:**")
            report_lines.append(f"  - mean: {vel_mean}")
            report_lines.append(f"  - std: {np.sqrt(np.diag(vel_cov))}")
            report_lines.append(f"  - covariance: {vel_cov}")
            report_lines.append(f"  - Suggested R_vel: diag({np.diag(vel_cov).tolist()})")
            report_lines.append("")

        # --- Yaw noise (1D) ---
        yaw_samples = np.array(nc.residuals[i]["yaw"])
        if len(yaw_samples) > 2:
            yaw_mean, yaw_std = fit_gaussian_1d(yaw_samples)
            report_lines.append(f"**Yaw noise:**")
            report_lines.append(f"  - mean: {yaw_mean:.6f}")
            report_lines.append(f"  - std: {yaw_std:.6f}")
            report_lines.append(f"  - Suggested R_yaw: {yaw_std**2:.6f}")
            report_lines.append("")

        # --- Size noise (2D) ---
        size_samples = np.array(nc.residuals[i]["size"])
        if len(size_samples) > 2:
            size_mean, size_cov = fit_gaussian_2d(size_samples)
            report_lines.append(f"**Size noise [dl, dw]:**")
            report_lines.append(f"  - mean: {size_mean}")
            report_lines.append(f"  - std: {np.sqrt(np.diag(size_cov))}")
            report_lines.append(f"  - covariance: {size_cov}")
            report_lines.append(f"  - Suggested R_size: diag({np.diag(size_cov).tolist()})")
            report_lines.append("")

        # --- Process noise (Q) estimates ---
        pos_step = np.array(nc.process_samples[i]["pos_step"])
        yaw_step = np.array(nc.process_samples[i]["yaw_step"])
        size_step = np.array(nc.process_samples[i]["size_step"])
        if len(pos_step) > 2:
            report_lines.append(f"**Process noise estimates (Q):**")
            report_lines.append(f"  - Pos step std: {np.std(pos_step, axis=0)}")
            report_lines.append(f"  - Yaw step std: {np.std(yaw_step) if len(yaw_step) > 0 else 'N/A'}")
            report_lines.append(f"  - Size step std: {np.std(size_step, axis=0)}")
            report_lines.append("")

        # --- Plots ---
        if HAS_MPL:
            plot_2d_noise(pos_samples, "Position", name, "m", save_dir)
            plot_2d_noise(np.array(nc.residuals[i]["vel"]), "Velocity", name, "m/s", save_dir)
            plot_2d_noise(np.array(nc.residuals[i]["size"]), "Size", name, "m", save_dir)
            plot_1d_noise(np.array(nc.residuals[i]["yaw"]), "Yaw", name, "rad", save_dir)

    # Write report
    report_path = os.path.join(save_dir, "noise_report.md")
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    print(f"Report written to {report_path}")
    if HAS_MPL:
        print(f"Plots saved to {save_dir}/")

    # Print summary table
    print("\n" + "=" * 70)
    print("Suggested R matrix diagonals (measurement noise variance):")
    print("=" * 70)
    print(f"{'Category':<14} {'R_pos_x':>10} {'R_pos_y':>10} {'R_yaw':>10} {'R_size_l':>10} {'R_size_w':>10} {'R_vel_x':>10} {'R_vel_y':>10}")
    print("-" * 70)
    for i in range(7):
        name = CATEGORY_NAMES[i]
        if len(nc.residuals[i]["pos"]) < 2:
            continue
        pos_cov = fit_gaussian_2d(np.array(nc.residuals[i]["pos"]))[1]
        size_cov = fit_gaussian_2d(np.array(nc.residuals[i]["size"]))[1]
        vel_cov = fit_gaussian_2d(np.array(nc.residuals[i]["vel"]))[1]
        yaw_std = fit_gaussian_1d(np.array(nc.residuals[i]["yaw"]))[1]
        print(f"{name:<14} {pos_cov[0,0]:10.4f} {pos_cov[1,1]:10.4f} {yaw_std**2:10.6f} {size_cov[0,0]:10.4f} {size_cov[1,1]:10.4f} {vel_cov[0,0]:10.4f} {vel_cov[1,1]:10.4f}")

    nc.summary()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Analyze KF noise residuals")
    parser.add_argument("noise_path", type=str, help="Path to noise_residuals.npz file")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output directory for plots and report")
    args = parser.parse_args()
    analyze(args.noise_path, args.output)

