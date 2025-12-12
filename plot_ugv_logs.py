#!/usr/bin/env python3
"""
Plot logs produced by ugv_mpc_mhe_cbf_mqtt.py.

Usage:
  python plot_ugv_logs.py                 # plots newest run in ./ugv_logs/
  python plot_ugv_logs.py --run <folder>  # plots a specific run folder
  python plot_ugv_logs.py --save          # also saves PNGs into the run folder
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def newest_run_folder(base: Path) -> Path:
    if not base.exists():
        raise FileNotFoundError(f"Base folder not found: {base.resolve()}")
    runs = [p for p in base.iterdir() if p.is_dir()]
    if not runs:
        raise FileNotFoundError(f"No run folders found in: {base.resolve()}")
    return max(runs, key=lambda p: p.stat().st_mtime)


def load_logs(run_dir: Path):
    states_path = run_dir / "states.csv"
    controls_path = run_dir / "controls.csv"
    if not states_path.exists():
        raise FileNotFoundError(f"Missing {states_path}")
    if not controls_path.exists():
        raise FileNotFoundError(f"Missing {controls_path}")

    states = np.genfromtxt(states_path, delimiter=",", names=True)
    controls = np.genfromtxt(controls_path, delimiter=",", names=True)

    # genfromtxt returns a scalar record if only one row; normalize to 1D
    if states.shape == ():
        states = states.reshape(1)
    if controls.shape == ():
        controls = controls.reshape(1)

    return states, controls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="ugv_logs", help="Base logs folder (default: ugv_logs)")
    ap.add_argument("--run", default=None, help="Specific run folder to plot")
    ap.add_argument("--save", action="store_true", help="Save figures as PNGs into the run folder")
    args = ap.parse_args()

    base = Path(args.base)
    run_dir = Path(args.run) if args.run else newest_run_folder(base)
    run_dir = run_dir.resolve()
    print(f"Using run folder: {run_dir}")

    states, controls = load_logs(run_dir)

    # ----------------------------
    # Figure 1: x, y, theta vs time
    # ----------------------------
    t = states["t"]
    x, y, th = states["x"], states["y"], states["theta"]
    xh, yh, thh = states["x_hat"], states["y_hat"], states["theta_hat"]

    fig1, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 7))
    ax[0].plot(t, x, label="x")
    ax[0].plot(t, xh, linestyle="--", label="x_hat")
    ax[0].set_ylabel("x [m]")
    ax[0].grid(True)
    ax[0].legend()

    ax[1].plot(t, y, label="y")
    ax[1].plot(t, yh, linestyle="--", label="y_hat")
    ax[1].set_ylabel("y [m]")
    ax[1].grid(True)
    ax[1].legend()

    ax[2].plot(t, th, label="theta")
    ax[2].plot(t, thh, linestyle="--", label="theta_hat")
    ax[2].set_ylabel("theta [rad]")
    ax[2].set_xlabel("time [s]")
    ax[2].grid(True)
    ax[2].legend()

    fig1.suptitle("State vs Time")
    fig1.tight_layout()

    # ----------------------------
    # Figure 2: XY trajectory
    # ----------------------------
    fig2, ax2 = plt.subplots(1, 1, figsize=(7, 7))
    ax2.plot(x, y, label="trajectory")
    ax2.scatter([x[0]], [y[0]], marker="o", label="start")
    ax2.scatter([x[-1]], [y[-1]], marker="x", label="end")

    # Goal (last logged)
    gx, gy = float(states["goal_x"][-1]), float(states["goal_y"][-1])
    ax2.scatter([gx], [gy], marker="*", s=150, label="goal")

    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("y [m]")
    ax2.set_aspect("equal", adjustable="box")
    ax2.grid(True)
    ax2.legend()
    fig2.suptitle("XY Path")
    fig2.tight_layout()

    # ----------------------------
    # Figure 3: controls vs time
    # ----------------------------
    tc = controls["t"]
    v, w = controls["v"], controls["w"]

    fig3, ax3 = plt.subplots(2, 1, sharex=True, figsize=(9, 5.5))
    ax3[0].plot(tc, v)
    ax3[0].set_ylabel("v [m/s]")
    ax3[0].grid(True)

    ax3[1].plot(tc, w)
    ax3[1].set_ylabel("w [rad/s]")
    ax3[1].set_xlabel("time [s]")
    ax3[1].grid(True)

    fig3.suptitle("Control Inputs vs Time")
    fig3.tight_layout()

    if args.save:
        fig1.savefig(run_dir / "state_vs_time.png", dpi=200, bbox_inches="tight")
        fig2.savefig(run_dir / "xy_path.png", dpi=200, bbox_inches="tight")
        fig3.savefig(run_dir / "controls_vs_time.png", dpi=200, bbox_inches="tight")
        print("Saved PNGs into the run folder.")

    plt.show()


if __name__ == "__main__":
    main()
