"""
Shared configuration and simple datatypes for the UGV MPC/MHE project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class Obstacle:
    """Circular obstacle."""
    x: float
    y: float
    r: float


@dataclass
class ControllerConfig:
    # ===========================
    # Timing / Horizons
    # ===========================
    dt: float = 0.1
    mpc_horizon: int = 20
    mhe_horizon: int = 15

    # ===========================
    # Unicycle limits
    # ===========================
    v_min: float = 0.0
    v_max: float = 1.2
    w_min: float = -1.8
    w_max: float = 1.8

    # ===========================
    # MPC cost weights
    # ===========================
    w_pos: float = 10.0
    w_theta: float = 0.5
    w_v: float = 0.05
    w_w: float = 0.02
    w_dv: float = 0.2
    w_dw: float = 0.1
    w_terminal_pos: float = 30.0
    w_terminal_theta: float = 2.0

    # ===========================
    # CBF (discrete-time)
    # ===========================
    cbf_alpha: float = 0.2          # larger -> more aggressive separation
    safety_margin: float = 0.20     # extra distance around obstacles
    w_slack: float = 500.0          # penalize CBF slack

    # ===========================
    # MHE noise covariances
    # ===========================
    R_meas: np.ndarray = field(default_factory=lambda: np.diag([0.03**2, 0.03**2, (3.0*np.pi/180.0)**2]))
    Q_proc: np.ndarray = field(default_factory=lambda: np.diag([0.02**2, 0.02**2, (2.0*np.pi/180.0)**2]))
    P_arrival: np.ndarray = field(default_factory=lambda: np.diag([0.2**2, 0.2**2, (15.0*np.pi/180.0)**2]))

    # ===========================
    # Goal / termination
    # ===========================
    goal_tol_pos: float = 0.08
    goal_tol_theta: float = 8.0 * np.pi / 180.0

    # ===========================
    # Real UGV size
    # ===========================
    wheelbase_L: float = 0.45        # meters (distance between wheels)
    theta_offset_rad: float = 0.0    # radians (calibrate later)

    # ===========================
    # Simulation noise (only used if SIMULATION=True in main.py)
    # ===========================
    meas_xy_std: float = 0.03
    meas_theta_std: float = 3.0 * np.pi / 180.0
    proc_xy_std: float = 0.01
    proc_theta_std: float = 1.0 * np.pi / 180.0
    
    
