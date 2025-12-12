"""
Moving Horizon Estimator (MHE) for the unicycle UGV.

Usage:
  from ugv_config import ControllerConfig
  from mhe import MHEEstimator

  mhe = MHEEstimator(cfg)
  mhe.push(z_meas, u_prev=u_last)
  if mhe.ready():
      x_hat = mhe.estimate()
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import casadi as ca

from ugv_config import ControllerConfig
from utils import ca_wrap_angle, ca_angle_diff, wrap_angle


class MHEEstimator:
    """
    Moving Horizon Estimation with dynamics:
      x_{k+1} = f(x_k, u_k) + e_k

    Measurements:
      z_k ≈ x_k  (angle residual uses wrapped difference)
    """
    def __init__(self, cfg: ControllerConfig):
        self.cfg = cfg
        self.W = int(cfg.mhe_horizon)
        self.dt = float(cfg.dt)
        self._build()

        self._z_buf: List[np.ndarray] = []
        self._u_buf: List[np.ndarray] = []
        self._x_arr = np.zeros(3, dtype=float)

        # init guess
        self._w0 = np.zeros(self._nX + self._nE, dtype=float)

    def push(self, z: np.ndarray, u_prev: Optional[np.ndarray] = None):
        """Push newest measurement and (optionally) previous applied control."""
        self._z_buf.append(np.array(z, dtype=float).reshape(3,))
        if u_prev is not None:
            self._u_buf.append(np.array(u_prev, dtype=float).reshape(2,))

        # keep only window size
        if len(self._z_buf) > self.W + 1:
            self._z_buf = self._z_buf[-(self.W + 1):]
        if len(self._u_buf) > self.W:
            self._u_buf = self._u_buf[-self.W:]

    def ready(self) -> bool:
        return (len(self._z_buf) >= 2)  # minimal

    def _build(self):
        cfg = self.cfg
        W = int(cfg.mhe_horizon)
        dt = float(cfg.dt)

        # decision variables
        X = ca.SX.sym("X", 3, W + 1)    # states
        E = ca.SX.sym("E", 3, W)        # process noise

        # parameters
        Zp = ca.SX.sym("Zp", 3, W + 1)  # measurements
        Up = ca.SX.sym("Up", 2, W)      # controls
        x_arr = ca.SX.sym("x_arr", 3)   # arrival prior

        def f(x, u):
            return ca.vertcat(
                x[0] + dt * u[0] * ca.cos(x[2]),
                x[1] + dt * u[0] * ca.sin(x[2]),
                ca_wrap_angle(x[2] + dt * u[1]),
            )

        R = np.array(cfg.R_meas, dtype=float)
        Q = np.array(cfg.Q_proc, dtype=float)
        P = np.array(cfg.P_arrival, dtype=float)

        Rinv = np.linalg.inv(R)
        Qinv = np.linalg.inv(Q)
        Pinv = np.linalg.inv(P)

        J = 0
        g_con = []
        lbg = []
        ubg = []

        # arrival cost
        x0_err = ca.vertcat(
            X[0, 0] - x_arr[0],
            X[1, 0] - x_arr[1],
            ca_angle_diff(X[2, 0], x_arr[2]),
        )
        J += ca.mtimes([x0_err.T, Pinv, x0_err])

        # measurement costs
        for k in range(W + 1):
            z_err = ca.vertcat(
                X[0, k] - Zp[0, k],
                X[1, k] - Zp[1, k],
                ca_angle_diff(X[2, k], Zp[2, k]),
            )
            J += ca.mtimes([z_err.T, Rinv, z_err])

        # dynamics + process noise costs
        for k in range(W):
            x_next = f(X[:, k], Up[:, k]) + E[:, k]
            g_con.append(X[:, k + 1] - x_next)
            lbg += [0.0, 0.0, 0.0]
            ubg += [0.0, 0.0, 0.0]

            e = E[:, k]
            J += ca.mtimes([e.T, Qinv, e])

        w = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(E, -1, 1))
        p = ca.vertcat(ca.reshape(Zp, -1, 1), ca.reshape(Up, -1, 1), x_arr)
        g_all = ca.vertcat(*g_con) if g_con else ca.SX.zeros(0, 1)

        opts = {
            "ipopt.print_level": 0,
            "ipopt.max_iter": 150,
            "print_time": False,
        }
        nlp = {"x": w, "f": J, "g": g_all, "p": p}
        self._solver = ca.nlpsol("mhe", "ipopt", nlp, opts)
        self._lbg = np.array(lbg, dtype=float)
        self._ubg = np.array(ubg, dtype=float)

        self._nX = 3 * (W + 1)
        self._nE = 3 * W
        self._W = W

    def estimate(self) -> np.ndarray:
        """
        Returns current state estimate x_hat (for the newest measurement).
        If not enough data for full horizon, pads with the oldest available.
        """
        if len(self._z_buf) == 0:
            return self._x_arr.copy()

        W = self._W
        z_list = self._z_buf.copy()
        u_list = self._u_buf.copy()

        # pad measurements to W+1
        if len(z_list) < W + 1:
            z0 = z_list[0]
            z_list = [z0] * (W + 1 - len(z_list)) + z_list
        else:
            z_list = z_list[-(W + 1):]

        # pad controls to W
        if len(u_list) < W:
            u0 = u_list[0] if u_list else np.zeros(2)
            u_list = [u0] * (W - len(u_list)) + u_list
        else:
            u_list = u_list[-W:]

        Z = np.stack(z_list, axis=1)  # (3, W+1)
        U = np.stack(u_list, axis=1)  # (2, W)

        p = np.concatenate([
            Z.reshape(-1, order="F"),
            U.reshape(-1, order="F"),
            self._x_arr.reshape(-1),
        ])

        sol = self._solver(x0=self._w0, p=p, lbg=self._lbg, ubg=self._ubg)
        w_opt = np.array(sol["x"]).squeeze()

        X_opt = w_opt[:self._nX].reshape((3, W + 1), order="F")
        x_hat = X_opt[:, -1].copy()
        x_hat[2] = wrap_angle(float(x_hat[2]))

        # update arrival prior (shifted) for next call
        self._x_arr = X_opt[:, 1].copy()
        self._x_arr[2] = wrap_angle(float(self._x_arr[2]))

        # warm start
        self._w0 = w_opt.copy()

        return x_hat
