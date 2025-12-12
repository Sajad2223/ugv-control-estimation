#!/usr/bin/env python3
"""
main.py — UGV MPC + MHE + CBF with MQTT goal updates

Behavior:
- Starts with a default goal.
- Updates goal when a new MQTT message arrives.
- When goal is reached: DOES NOT EXIT. Holds v=w=0 and waits for a new goal.
- Exits only on Ctrl+C, then saves logs to ugv_logs/YYYY-MM-DD_HH-MM-SS/

Expected project files (your modular project):
  - ugv_config.py   (ControllerConfig, Obstacle)
  - mpc_cbf.py      (MPCController with solve(x_hat, goal)->(u, info) or u)
  - mhe.py          (MHEEstimator with reset/push/ready/estimate)
  - mqtt_goal.py    (MQTTGoalSubscriber compatible with either:
                        A) goal_updated Event + get_goal()
                        B) get_goal_if_new() )
"""

import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from ugv_config import ControllerConfig, Obstacle
from mpc_cbf import MPCController
from mhe import MHEEstimator

# Your mqtt_goal.py should exist in the folder
from mqtt_goal import MQTTGoalSubscriber

# Optional: if your mqtt_goal.py exposes load_mqtt_cfg(), we’ll print config.
try:
    from mqtt_goal import load_mqtt_cfg  # type: ignore
except Exception:
    load_mqtt_cfg = None  # type: ignore


# ===========================
# Helpers
# ===========================
def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def angle_diff(a: float, b: float) -> float:
    return wrap_angle(a - b)


def timestamp_folder(base: str = "ugv_logs") -> Path:
    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    p = Path(base) / now
    p.mkdir(parents=True, exist_ok=True)
    return p


def plant_step_unicycle(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    v, w = float(u[0]), float(u[1])
    return np.array(
        [
            x[0] + dt * v * math.cos(x[2]),
            x[1] + dt * v * math.sin(x[2]),
            wrap_angle(x[2] + dt * w),
        ],
        dtype=float,
    )


def get_measurement_sim(x_true: np.ndarray, cfg: ControllerConfig) -> np.ndarray:
    """Simulated measurement with Gaussian noise (uses cfg sigmas if present)."""
    z = x_true.copy()

    # These exist in the single-file version; if not in your cfg, fall back to small noise.
    sigma_xy = float(getattr(cfg, "meas_sigma_xy", 0.02))
    sigma_th = float(getattr(cfg, "meas_sigma_theta", 2.0 * math.pi / 180.0))

    z[0] += np.random.randn() * sigma_xy
    z[1] += np.random.randn() * sigma_xy
    z[2] = wrap_angle(z[2] + np.random.randn() * sigma_th)
    return z


def goal_reached(x: np.ndarray, g: np.ndarray, cfg: ControllerConfig) -> bool:
    dp = math.hypot(float(x[0] - g[0]), float(x[1] - g[1]))
    dth = abs(angle_diff(float(x[2]), float(g[2])))
    return (dp <= float(cfg.goal_tol_pos)) and (dth <= float(cfg.goal_tol_theta))


def save_logs(out_dir: Path, states: np.ndarray, controls: np.ndarray) -> None:
    """
    states.csv columns:
      t,x_true,y_true,theta_true,x_hat,y_hat,theta_hat,goal_x,goal_y,goal_theta

    controls.csv columns:
      t,v,w,mpc_success,mpc_cost
    """
    states_path = out_dir / "states.csv"
    controls_path = out_dir / "controls.csv"

    if states.size > 0:
        np.savetxt(
            states_path,
            states,
            delimiter=",",
            header="t,x_true,y_true,theta_true,x_hat,y_hat,theta_hat,goal_x,goal_y,goal_theta",
            comments="",
        )
    if controls.size > 0:
        np.savetxt(
            controls_path,
            controls,
            delimiter=",",
            header="t,v,w,mpc_success,mpc_cost",
            comments="",
        )


def _get_new_goal(goal_sub, current_goal: np.ndarray) -> Tuple[Optional[np.ndarray], bool]:
    """
    Supports BOTH subscriber styles:
      A) goal_updated Event + get_goal()
      B) get_goal_if_new() -> (goal, is_new)
    """
    # Style B
    if hasattr(goal_sub, "get_goal_if_new"):
        try:
            g, is_new = goal_sub.get_goal_if_new()  # type: ignore
            if is_new and g is not None:
                return np.array(g, dtype=float).reshape(3), True
        except Exception:
            pass

    # Style A
    if hasattr(goal_sub, "goal_updated") and hasattr(goal_sub, "get_goal"):
        try:
            if goal_sub.goal_updated.is_set():  # type: ignore
                g = goal_sub.get_goal()          # type: ignore
                goal_sub.goal_updated.clear()    # type: ignore
                return np.array(g, dtype=float).reshape(3), True
        except Exception:
            pass

    return None, False


# ===========================
# Main
# ===========================
def main():
    np.random.seed(0)

    cfg = ControllerConfig()

    # --- Obstacles (edit to your environment) ---
    # If your cfg already contains obstacles elsewhere, you can replace this list.
    obstacles = [
        Obstacle(x=1.5, y=0.5, r=0.30),
        # Obstacle(x=2.2, y=1.6, r=0.25),
    ]

    # --- Default goal (will be updated by MQTT) ---
    goal_default = np.array([3.0, 2.0, 0.0], dtype=float)

    # --- Logging folder ---
    out_dir = timestamp_folder(base="ugv_logs")
    print(f"Logging to: {out_dir}")

    # Optional: print mqtt cfg similar to your earlier output
    if load_mqtt_cfg is not None:
        try:
            mc = load_mqtt_cfg()
            # handle either dict or dataclass
            if isinstance(mc, dict):
                print(f"Receiver config -> host={mc.get('host')} port={mc.get('port')} tls={mc.get('tls')} "
                      f"topic={mc.get('topic', mc.get('topic_goal', mc.get('topic_goal')))} qos={mc.get('qos')}")
            else:
                # best-effort
                print(f"Receiver config -> host={getattr(mc,'host',None)} port={getattr(mc,'port',None)} "
                      f"tls={getattr(mc,'tls',None)} topic={getattr(mc,'topic',None)} qos={getattr(mc,'qos',None)}")
        except Exception:
            pass

    # Save config snapshot
    try:
        with open(out_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "default_goal": goal_default.tolist(),
                    "obstacles": [vars(o) for o in obstacles],
                    "dt": float(cfg.dt),
                    "mpc_horizon": int(getattr(cfg, "mpc_horizon", -1)),
                    "mhe_horizon": int(getattr(cfg, "mhe_horizon", -1)),
                },
                f,
                indent=2,
            )
    except Exception:
        pass

    # --- MQTT subscriber ---
    # Works whether MQTTGoalSubscriber expects (initial_goal=...) or (default_goal=...) or positional.
    try:
        goal_sub = MQTTGoalSubscriber(initial_goal=goal_default)
    except TypeError:
        try:
            goal_sub = MQTTGoalSubscriber(default_goal=goal_default)
        except TypeError:
            goal_sub = MQTTGoalSubscriber(goal_default)

    if hasattr(goal_sub, "start"):
        goal_sub.start()

    # --- Controllers ---
    mpc = MPCController(cfg, obstacles)
    mhe = MHEEstimator(cfg)

    # --- Initial condition ---
    x_true = np.array([0.0, 0.0, 0.0], dtype=float)
    z0 = get_measurement_sim(x_true, cfg)
    if hasattr(mhe, "reset"):
        mhe.reset(z0)
    if hasattr(mhe, "push"):
        mhe.push(z0, u_prev=None)
    x_hat = z0.copy()

    # --- Logs in RAM ---
    state_log = []
    control_log = []

    t = 0.0
    u_prev = None
    goal = goal_default.copy()

    arrived = False
    print_every = 1.0
    next_print_t = print_every

    # checkpoint save every ~2s
    checkpoint_steps = max(1, int(2.0 / float(cfg.dt)))

    print("Running... (Ctrl+C to stop)")
    try:
        k = 0
        while True:
            # 1) Check MQTT for a new goal (non-blocking)
            new_goal, is_new = _get_new_goal(goal_sub, goal)
            if is_new and new_goal is not None:
                goal = new_goal
                arrived = False
                print(f"[MAIN] ▶ New goal set to: {goal.tolist()}")

            # 2) If arrived, hold; else run MPC
            if arrived:
                u = np.array([0.0, 0.0], dtype=float)
                info = {"success": True, "cost": 0.0}
            else:
                out = mpc.solve(x_hat, goal)
                # Some implementations return (u, info), others only u
                if isinstance(out, tuple) and len(out) >= 2:
                    u, info = out[0], out[1]
                else:
                    u, info = out, {"success": True, "cost": 0.0}
                u = np.array(u, dtype=float).reshape(2)

            # 3) Simulate + MHE update
            x_true = plant_step_unicycle(x_true, u, float(cfg.dt))
            z = get_measurement_sim(x_true, cfg)

            if hasattr(mhe, "push"):
                mhe.push(z, u_prev=u_prev)
            if hasattr(mhe, "ready") and mhe.ready():
                x_hat = mhe.estimate()
            else:
                x_hat = z.copy()

            # 4) Arrival logic: DO NOT EXIT; switch to waiting mode
            if (not arrived) and goal_reached(x_hat, goal, cfg):
                arrived = True
                print(f"✅ Goal reached at t={t:.2f}s, x_hat={x_hat}, goal={goal}")
                print("🟡 Waiting for a new goal on MQTT... (Ctrl+C to stop)")

            # 5) Print status periodically
            if t >= next_print_t:
                print(
                    f"t={t:3.1f}s  x_hat=({x_hat[0]:.2f},{x_hat[1]:.2f},{x_hat[2]:.2f})  "
                    f"goal=({goal[0]:.2f},{goal[1]:.2f},{goal[2]:.2f})  v,w=({u[0]:.2f},{u[1]:.2f})"
                )
                next_print_t += print_every

            # 6) Log
            state_log.append(
                [t, x_true[0], x_true[1], x_true[2], x_hat[0], x_hat[1], x_hat[2], goal[0], goal[1], goal[2]]
            )
            mpc_success = int(bool(info.get("success", True)))
            mpc_cost = float(info.get("cost", 0.0))
            control_log.append([t, float(u[0]), float(u[1]), mpc_success, mpc_cost])

            # 7) Periodic checkpoint save
            if (k % checkpoint_steps == 0) and k > 0:
                save_logs(out_dir, np.array(state_log), np.array(control_log))

            # 8) Advance
            u_prev = u.copy()
            t += float(cfg.dt)
            k += 1

    except KeyboardInterrupt:
        print("\nStopping (Ctrl+C). Saving logs...")

    finally:
        # Final save
        try:
            save_logs(out_dir, np.array(state_log), np.array(control_log))
            print("✅ Saved logs:")
            print(f"  {out_dir / 'states.csv'}")
            print(f"  {out_dir / 'controls.csv'}")
        except Exception as e:
            print("❌ Failed saving logs:", e)

        # Stop MQTT
        try:
            if hasattr(goal_sub, "stop"):
                goal_sub.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
