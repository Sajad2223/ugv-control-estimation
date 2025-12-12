"""
Small helper functions shared by main/MPC/MHE.

Replace `plant_step()` and `get_measurement()` with your real robot interfaces.
"""

from __future__ import annotations

import os
import time
import math
from pathlib import Path
from typing import Tuple

import numpy as np
import casadi as ca

from ugv_config import ControllerConfig


# -----------------------------
# Angle helpers (numpy)
# -----------------------------
def wrap_angle(theta: float) -> float:
    """Wrap to (-pi, pi]."""
    t = (theta + math.pi) % (2 * math.pi) - math.pi
    # keep +pi rather than -pi
    if t <= -math.pi:
        t += 2 * math.pi
    return t


def angle_diff(a: float, b: float) -> float:
    """Shortest signed difference a - b (wrapped)."""
    return wrap_angle(a - b)


# -----------------------------
# Angle helpers (CasADi)
# -----------------------------
def ca_wrap_angle(theta):
    return ca.atan2(ca.sin(theta), ca.cos(theta))


def ca_angle_diff(a, b):
    return ca_wrap_angle(a - b)


# -----------------------------
# Logging folder helper
# -----------------------------
def timestamp_folder(root: str = "ugv_logs") -> Path:
    ts = time.strftime("%Y-%m-%d_%H-%M-%S")
    p = Path(root) / ts
    p.mkdir(parents=True, exist_ok=True)
    return p


# -----------------------------
# MQTT config loader (mirrors your receiver)
# -----------------------------
def load_mqtt_cfg(default_topic: str) -> Tuple[str, int, bool, str, str, str, int]:
    """
    Mirrors your receiver's logic:
      - default host broker.hivemq.com
      - if host ends with .hivemq.cloud:
          - requires username/password
          - uses TLS/8883
        else uses MQTT_PORT (default 1883)

    Returns: (host, port, tls, user, pwd, topic, qos)
    """
    host = os.getenv("HIVEMQ_HOST", "broker.hivemq.com").strip()
    user = os.getenv("HIVEMQ_USERNAME", "").strip()
    pwd  = os.getenv("HIVEMQ_PASSWORD", "").strip()
    qos = int(os.getenv("MQTT_QOS", "0"))

    # Prefer per-purpose topic env var, but also accept MQTT_TOPIC (for compatibility with your receiver).
    topic = os.getenv("MQTT_GOAL_TOPIC", "").strip()
    if not topic:
        topic = os.getenv("MQTT_TOPIC", default_topic).strip()

    if host.endswith(".hivemq.cloud"):
        if not user or not pwd:
            print("⚠️  HIVEMQ_HOST looks like Cloud, but username/password missing -> falling back to public broker.")
            host, port, tls = "broker.hivemq.com", 1883, False
        else:
            port, tls = 8883, True
    else:
        port = int(os.getenv("MQTT_PORT", "1883"))
        tls = False

    return host, port, tls, user, pwd, topic, qos


# -----------------------------
# Unicycle plant (SIMULATION mode)
# -----------------------------
def plant_step(x: np.ndarray, u: np.ndarray, cfg: ControllerConfig) -> np.ndarray:
    """
    One step of unicycle model with optional process noise.
    u = [v, w]
    """
    dt = cfg.dt
    v, w = float(u[0]), float(u[1])

    x_next = x.copy()
    x_next[0] += dt * v * math.cos(float(x[2]))
    x_next[1] += dt * v * math.sin(float(x[2]))
    x_next[2] = wrap_angle(float(x[2]) + dt * w)

    # process noise (simulation only)
    x_next[0] += np.random.randn() * cfg.proc_xy_std
    x_next[1] += np.random.randn() * cfg.proc_xy_std
    x_next[2] = wrap_angle(x_next[2] + np.random.randn() * cfg.proc_theta_std)

    return x_next


def get_measurement(x_true: np.ndarray, cfg: ControllerConfig) -> np.ndarray:
    """
    Simple measurement model: z = x_true + noise (angle wrapped).
    """
    z = x_true.copy()
    z[0] += np.random.randn() * cfg.meas_xy_std
    z[1] += np.random.randn() * cfg.meas_xy_std
    z[2] = wrap_angle(float(z[2]) + np.random.randn() * cfg.meas_theta_std)
    return z

def create_run_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    # folder name: YYYY-MM-DD_HH-MM-SS
    import datetime
    name = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_logs(run_dir: Path, ts: np.ndarray, X_true: np.ndarray, X_hat: np.ndarray, U: np.ndarray, goals: np.ndarray):
    """
    states.csv columns: t, x_true, y_true, th_true, x_hat, y_hat, th_hat
    controls.csv columns: t, v, w
    goals.csv columns: t, gx, gy, gth
    """
    states_path = run_dir / "states.csv"
    controls_path = run_dir / "controls.csv"
    goals_path = run_dir / "goals.csv"

    states = np.column_stack([ts, X_true, X_hat])
    np.savetxt(states_path, states, delimiter=",",
               header="t,x_true,y_true,theta_true,x_hat,y_hat,theta_hat", comments="")

    controls = np.column_stack([ts, U])
    np.savetxt(controls_path, controls, delimiter=",",
               header="t,v,w", comments="")

    goals_out = np.column_stack([ts, goals])
    np.savetxt(goals_path, goals_out, delimiter=",",
               header="t,gx,gy,gtheta", comments="")

