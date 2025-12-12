#!/usr/bin/env python3
"""
main_hw.py — REAL robot loop (Raspberry Pi)

Sensors instead of simulation:
- DWM1001 gives x,y  (see DWM_test.py)
- WT901 IMU gives theta (yaw) (see IMU_test.py) with configurable offset
- Sends left/right wheel speeds over UART (see UART_test.py)

Still keeps:
- MQTT goal updates
- MPC+CBF control (v,w)
- MHE estimator
- Data logging to ugv_logs/YYYY-MM-DD_HH-MM-SS/
- Runs forever until Ctrl+C (does NOT exit when goal reached)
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
from mqtt_goal import MQTTGoalSubscriber

from hw_io import DWMConfig, DWM1001Reader, IMUConfig, WT901YawReader, UARTConfig, WheelUART, vw_to_wheels


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def angle_diff(a: float, b: float) -> float:
    return wrap_angle(a - b)


def goal_reached(x_hat: np.ndarray, goal: np.ndarray, cfg: ControllerConfig) -> bool:
    dp = math.hypot(float(x_hat[0] - goal[0]), float(x_hat[1] - goal[1]))
    dth = abs(angle_diff(float(x_hat[2]), float(goal[2])))
    return (dp <= float(cfg.goal_tol_pos)) and (dth <= float(cfg.goal_tol_theta))


def timestamp_folder(base: str = "ugv_logs") -> Path:
    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    p = Path(base) / now
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_logs(out_dir: Path, states: np.ndarray, controls: np.ndarray) -> None:
    states_path = out_dir / "states.csv"
    controls_path = out_dir / "controls.csv"

    if states.size > 0:
        np.savetxt(
            states_path,
            states,
            delimiter=",",
            header="t,x_meas,y_meas,theta_meas,x_hat,y_hat,theta_hat,goal_x,goal_y,goal_theta",
            comments="",
        )
    if controls.size > 0:
        np.savetxt(
            controls_path,
            controls,
            delimiter=",",
            header="t,v,w,v_left,v_right,arrived,mpc_success,mpc_cost",
            comments="",
        )


def get_new_goal(goal_sub, current_goal: np.ndarray) -> Tuple[Optional[np.ndarray], bool]:
    if hasattr(goal_sub, "get_goal_if_new"):
        g, is_new = goal_sub.get_goal_if_new()
        if is_new and g is not None:
            return np.array(g, dtype=float).reshape(3), True

    if hasattr(goal_sub, "goal_updated") and hasattr(goal_sub, "get_goal"):
        if goal_sub.goal_updated.is_set():
            g = goal_sub.get_goal()
            goal_sub.goal_updated.clear()
            return np.array(g, dtype=float).reshape(3), True

    return None, False


def main():
    cfg = ControllerConfig()

    # Wheelbase (distance between wheels), required for v,w -> wheel speeds
    L = float(getattr(cfg, "wheelbase_L", 0.45))

    # Theta offset (rad) — tweak later for calibration
    theta_offset = float(getattr(cfg, "theta_offset_rad", 0.0))

    # Obstacles (edit to your environment)
    obstacles = [Obstacle(x=1.5, y=0.5, r=0.30)]

    out_dir = timestamp_folder("ugv_logs")
    print(f"Logging to: {out_dir}")

    # Save config snapshot
    try:
        with open(out_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "wheelbase_L": L,
                    "theta_offset_rad": theta_offset,
                    "dt": float(cfg.dt),
                    "default_goal": [3.0, 2.0, 0.0],
                    "obstacles": [vars(o) for o in obstacles],
                    "ports": {"dwm": "/dev/ttyACM0", "imu": "/dev/ttyAMA1", "uart": "/dev/ttyAMA2"},
                },
                f,
                indent=2,
            )
    except Exception:
        pass

    # Hardware IO (ports match your test scripts)
    dwm = DWM1001Reader(DWMConfig(port="/dev/ttyACM0", baudrate=115200))
    imu = WT901YawReader(IMUConfig(port="/dev/ttyAMA1", baudrate=9600, theta_offset_rad=theta_offset))
    uart = WheelUART(UARTConfig(port="/dev/ttyAMA2", baudrate=115200))

    dwm.start()
    imu.start()

    # MQTT goal subscriber
    goal_default = np.array([3.0, 2.0, 0.0], dtype=float)
    try:
        goal_sub = MQTTGoalSubscriber(initial_goal=goal_default)
    except TypeError:
        try:
            goal_sub = MQTTGoalSubscriber(default_goal=goal_default)
        except TypeError:
            goal_sub = MQTTGoalSubscriber(goal_default)

    if hasattr(goal_sub, "start"):
        goal_sub.start()

    # MPC + MHE
    mpc = MPCController(cfg, obstacles)
    mhe = MHEEstimator(cfg)

    print("Waiting for first valid sensor readings (UWB + IMU)...")
    z0 = None
    t0 = time.time()
    while z0 is None and time.time() - t0 < 10.0:
        xy, age_xy = dwm.get_xy()
        th, age_th = imu.get_theta()
        if xy is not None and th is not None:
            z0 = np.array([xy[0], xy[1], th], dtype=float)
            break
        time.sleep(0.05)

    if z0 is None:
        raise RuntimeError("No valid UWB/IMU data within 10 seconds. Check serial ports & wiring.")

    if hasattr(mhe, "reset"):
        mhe.reset(z0)
    if hasattr(mhe, "push"):
        mhe.push(z0, u_prev=None)

    x_hat = z0.copy()
    goal = goal_default.copy()
    arrived = False

    state_log = []
    control_log = []

    t = 0.0
    u_prev = np.array([0.0, 0.0], dtype=float)

    print_every = 1.0
    next_print_t = print_every

    print("Running REAL robot loop... (Ctrl+C to stop)")

    try:
        while True:
            loop_start = time.time()

            # MQTT goal update
            new_goal, is_new = get_new_goal(goal_sub, goal)
            if is_new and new_goal is not None:
                goal = new_goal
                arrived = False
                print(f"[MAIN] ▶ New goal set to: {goal.tolist()}")

            # Read sensors
            xy, age_xy = dwm.get_xy()
            th, age_th = imu.get_theta()

            sensor_ok = (xy is not None) and (th is not None) and (age_xy < 0.5) and (age_th < 0.5)

            if not sensor_ok:
                v, w = 0.0, 0.0
                info = {"success": False, "cost": 0.0}
                x_meas, y_meas, th_meas = float("nan"), float("nan"), float("nan")
            else:
                x_meas, y_meas, th_meas = float(xy[0]), float(xy[1]), float(th)
                z = np.array([x_meas, y_meas, th_meas], dtype=float)

                # MHE
                if hasattr(mhe, "push"):
                    mhe.push(z, u_prev=u_prev)
                if hasattr(mhe, "ready") and mhe.ready():
                    x_hat = mhe.estimate()
                else:
                    x_hat = z.copy()

                # arrival logic (do not exit)
                if (not arrived) and goal_reached(x_hat, goal, cfg):
                    arrived = True
                    print(f"✅ Goal reached at t={t:.2f}s, x_hat={x_hat}, goal={goal}")
                    print("🟡 Holding position; waiting for a new goal on MQTT... (Ctrl+C to stop)")

                # MPC
                if arrived:
                    v, w = 0.0, 0.0
                    info = {"success": True, "cost": 0.0}
                else:
                    out = mpc.solve(x_hat, goal)
                    if isinstance(out, tuple) and len(out) >= 2:
                        u, info = out[0], out[1]
                    else:
                        u, info = out, {"success": True, "cost": 0.0}
                    u = np.array(u, dtype=float).reshape(2)
                    v, w = float(u[0]), float(u[1])

            # Convert to wheel speeds + send
            v_left, v_right = vw_to_wheels(v, w, L)
            uart.send_wheel_speeds(v_left, v_right)

            # Log
            state_log.append([t, x_meas, y_meas, th_meas, x_hat[0], x_hat[1], x_hat[2], goal[0], goal[1], goal[2]])
            mpc_success = int(bool(info.get("success", True)))
            mpc_cost = float(info.get("cost", 0.0))
            control_log.append([t, v, w, v_left, v_right, int(arrived), mpc_success, mpc_cost])

            if t >= next_print_t:
                print(
                    f"t={t:3.1f}s  x_hat=({x_hat[0]:.2f},{x_hat[1]:.2f},{x_hat[2]:.2f})  "
                    f"goal=({goal[0]:.2f},{goal[1]:.2f},{goal[2]:.2f})  "
                    f"v,w=({v:.2f},{w:.2f})  L,R=({v_left:.2f},{v_right:.2f})"
                )
                next_print_t += print_every

            # Timing
            u_prev = np.array([v, w], dtype=float)
            t += float(cfg.dt)

            elapsed = time.time() - loop_start
            time.sleep(max(0.0, float(cfg.dt) - elapsed))

    except KeyboardInterrupt:
        print("\nStopping (Ctrl+C). Sending zeros and saving logs...")

    finally:
        try:
            uart.stop()
        except Exception:
            pass
        try:
            uart.close()
        except Exception:
            pass
        try:
            dwm.stop()
        except Exception:
            pass
        try:
            imu.stop()
        except Exception:
            pass
        try:
            if hasattr(goal_sub, "stop"):
                goal_sub.stop()
        except Exception:
            pass

        save_logs(out_dir, np.array(state_log), np.array(control_log))
        print("✅ Saved logs:")
        print(f"  {out_dir / 'states.csv'}")
        print(f"  {out_dir / 'controls.csv'}")


if __name__ == "__main__":
    main()
