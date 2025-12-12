"""
MPC + CBF controller (unicycle UGV).

Usage:
  from ugv_config import ControllerConfig, Obstacle
  from mpc_cbf import MPCController
  mpc = MPCController(cfg, obstacles)
  u, info = mpc.solve(x_hat, goal)    # u = [v, w]
"""

from __future__ import annotations

from typing import List, Dict, Tuple

import numpy as np
import casadi as ca

from ugv_config import ControllerConfig, Obstacle
from utils import ca_wrap_angle, ca_angle_diff, wrap_angle


class MPCController:
    def __init__(self, cfg: ControllerConfig, obstacles: List[Obstacle]):
        self.cfg = cfg
        self.obstacles = obstacles
        self._build()

        # warm-start holders
        self._u_init = np.zeros((2, cfg.mpc_horizon))
        self._x_init = np.zeros((3, cfg.mpc_horizon + 1))

    def _build(self):
        cfg = self.cfg
        N = cfg.mpc_horizon
        dt = cfg.dt

        # Decision variables:
        X = ca.SX.sym("X", 3, N + 1)   # states
        U = ca.SX.sym("U", 2, N)       # controls
        # CBF slacks: one slack per obstacle per step
        S = ca.SX.sym("S", len(self.obstacles), N) if len(self.obstacles) else ca.SX.zeros(0, N)

        # Parameters:
        x0 = ca.SX.sym("x0", 3)
        g = ca.SX.sym("g", 3)  # goal

        def f(x, u):
            return ca.vertcat(
                x[0] + dt * u[0] * ca.cos(x[2]),
                x[1] + dt * u[0] * ca.sin(x[2]),
                ca_wrap_angle(x[2] + dt * u[1]),
            )

        J = 0
        g_con = []
        lbg = []
        ubg = []

        # initial constraint
        g_con.append(X[:, 0] - x0)
        lbg += [0.0, 0.0, 0.0]
        ubg += [0.0, 0.0, 0.0]

        for k in range(N):
            # dynamics
            x_next = f(X[:, k], U[:, k])
            g_con.append(X[:, k + 1] - x_next)
            lbg += [0.0, 0.0, 0.0]
            ubg += [0.0, 0.0, 0.0]

            # bounds on u
            g_con.append(U[0, k]); lbg.append(cfg.v_min); ubg.append(cfg.v_max)
            g_con.append(U[1, k]); lbg.append(cfg.w_min); ubg.append(cfg.w_max)

            # tracking cost (stage)
            pos_err = X[0:2, k] - g[0:2]
            th_err = ca_angle_diff(X[2, k], g[2])
            J += cfg.w_pos * ca.dot(pos_err, pos_err) + cfg.w_theta * (th_err ** 2)
            J += cfg.w_v * (U[0, k] ** 2) + cfg.w_w * (U[1, k] ** 2)

            if k > 0:
                dv = U[0, k] - U[0, k - 1]
                dw = U[1, k] - U[1, k - 1]
                J += cfg.w_dv * (dv ** 2) + cfg.w_dw * (dw ** 2)

            # CBF constraints (discrete-time) with slack
            for i, ob in enumerate(self.obstacles):
                r_safe = ob.r + cfg.safety_margin
                h_k = (X[0, k] - ob.x) ** 2 + (X[1, k] - ob.y) ** 2 - (r_safe ** 2)
                h_kp1 = (X[0, k + 1] - ob.x) ** 2 + (X[1, k + 1] - ob.y) ** 2 - (r_safe ** 2)

                s = S[i, k]  # slack >= 0
                # h_{k+1} - (1-alpha) h_k + s >= 0
                g_con.append(h_kp1 - (1.0 - cfg.cbf_alpha) * h_k + s)
                lbg.append(0.0); ubg.append(ca.inf)

                # slack bounds
                g_con.append(s)
                lbg.append(0.0); ubg.append(ca.inf)

                # slack penalty
                J += cfg.w_slack * (s ** 2)

        # terminal cost
        pos_errN = X[0:2, N] - g[0:2]
        th_errN = ca_angle_diff(X[2, N], g[2])
        J += cfg.w_terminal_pos * ca.dot(pos_errN, pos_errN) + cfg.w_terminal_theta * (th_errN ** 2)

        # pack
        w = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1), ca.reshape(S, -1, 1))
        p = ca.vertcat(x0, g)
        g_all = ca.vertcat(*g_con)

        opts = {
            "ipopt.print_level": 0,
            "ipopt.max_iter": 200,
            "print_time": False,
        }
        nlp = {"x": w, "f": J, "g": g_all, "p": p}
        self._solver = ca.nlpsol("mpc", "ipopt", nlp, opts)
        self._lbg = np.array(lbg, dtype=float)
        self._ubg = np.array(ubg, dtype=float)

        self._nX = 3 * (N + 1)
        self._nU = 2 * N
        self._nS = (len(self.obstacles) * N) if len(self.obstacles) else 0
        self._N = N

    def solve(self, x0: np.ndarray, goal: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Solve MPC and return u0 = [v, w].
        """
        cfg = self.cfg
        N = self._N

        x0 = np.array(x0, dtype=float).reshape(3,)
        goal = np.array(goal, dtype=float).reshape(3,)
        x0[2] = wrap_angle(float(x0[2]))
        goal[2] = wrap_angle(float(goal[2]))

        # Warm start vector
        X_init = self._x_init.copy()
        U_init = self._u_init.copy()

        # If very first call: initialize toward goal
        if not np.any(X_init):
            X_init[:, 0] = x0
            for k in range(N):
                # naive straight-line
                dx = goal[0] - X_init[0, k]
                dy = goal[1] - X_init[1, k]
                desired_theta = np.arctan2(dy, dx)
                th_err = wrap_angle(desired_theta - X_init[2, k])
                U_init[0, k] = np.clip(0.8 * np.hypot(dx, dy), cfg.v_min, cfg.v_max)
                U_init[1, k] = np.clip(2.0 * th_err, cfg.w_min, cfg.w_max)
                X_init[:, k + 1] = np.array([
                    X_init[0, k] + cfg.dt * U_init[0, k] * np.cos(X_init[2, k]),
                    X_init[1, k] + cfg.dt * U_init[0, k] * np.sin(X_init[2, k]),
                    wrap_angle(X_init[2, k] + cfg.dt * U_init[1, k]),
                ])

        # Pack initial guess: X, U, S
        w0 = np.concatenate([
            X_init.reshape(-1, order="F"),
            U_init.reshape(-1, order="F"),
            np.zeros(self._nS, dtype=float),
        ])

        p = np.concatenate([x0, goal])

        sol = self._solver(x0=w0, p=p, lbg=self._lbg, ubg=self._ubg)
        w_opt = np.array(sol["x"]).squeeze()

        X_opt = w_opt[:self._nX].reshape((3, N + 1), order="F")
        U_opt = w_opt[self._nX:self._nX + self._nU].reshape((2, N), order="F")

        # store warm start (shift)
        self._x_init = np.hstack([X_opt[:, 1:], X_opt[:, -1:]])
        self._u_init = np.hstack([U_opt[:, 1:], U_opt[:, -1:]])

        u0 = U_opt[:, 0].copy()
        info = {
            "cost": float(sol["f"]),
            "success": bool(self._solver.stats().get("success", False)),
            "return_status": self._solver.stats().get("return_status", ""),
        }
        return u0, info
