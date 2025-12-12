"""
hw_io.py

Hardware IO for Raspberry Pi:
- DWM1001 UWB (x,y) using the same serial port & command sequence as DWM_test.py
- WT901 IMU yaw -> theta using the same serial port & packet parsing as IMU_test.py
- UART writer for left/right wheel speeds using the same device as UART_test.py

Dependencies:
  pip install pyserial numpy
"""

from __future__ import annotations

import struct
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import serial


def wrap_angle_rad(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


@dataclass
class DWMConfig:
    port: str = "/dev/ttyACM0"
    baudrate: int = 115200
    read_timeout_s: float = 0.2


class DWM1001Reader:
    """Reads UWB position from DWM1001 'lec' output."""

    def __init__(self, cfg: DWMConfig):
        self.cfg = cfg
        self._ser: Optional[serial.Serial] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

        self._lock = threading.Lock()
        self._xy = np.array([np.nan, np.nan], dtype=float)
        self._t_last = 0.0

    def start(self) -> None:
        self._ser = serial.Serial(
            port=self.cfg.port,
            baudrate=self.cfg.baudrate,
            timeout=self.cfg.read_timeout_s,
        )

        # Same init commands as your DWM_test.py
        self._ser.write(b"\r\r")
        time.sleep(1.0)
        self._ser.write(b"lec\r")
        time.sleep(1.0)

        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._ser is not None:
            try:
                self._ser.write(b"\r")
            except Exception:
                pass
            try:
                self._ser.close()
            except Exception:
                pass
        self._ser = None

    def get_xy(self) -> Tuple[Optional[np.ndarray], float]:
        """Returns (xy, age_seconds)."""
        with self._lock:
            if not np.isfinite(self._xy).all():
                return None, float("inf")
            age = max(0.0, time.time() - self._t_last)
            return self._xy.copy(), age

    def _run(self) -> None:
        assert self._ser is not None
        while not self._stop.is_set():
            try:
                line = self._ser.readline()
            except Exception:
                time.sleep(0.01)
                continue

            if not line:
                continue

            try:
                s = line.decode(errors="ignore").strip()
                parts = s.split(",")
                if "POS" in parts:
                    i = parts.index("POS")
                    x_pos = float(parts[i + 1])
                    y_pos = float(parts[i + 2])
                    with self._lock:
                        self._xy[:] = [x_pos, y_pos]
                        self._t_last = time.time()
            except Exception:
                continue


@dataclass
class IMUConfig:
    port: str = "/dev/ttyAMA1"
    baudrate: int = 9600
    read_timeout_s: float = 0.1
    theta_offset_rad: float = 0.0


class WT901YawReader:
    """Reads yaw from WT901 packets and returns theta in radians."""

    def __init__(self, cfg: IMUConfig):
        self.cfg = cfg
        self._ser: Optional[serial.Serial] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

        self._lock = threading.Lock()
        self._theta = float("nan")
        self._t_last = 0.0

    def start(self) -> None:
        self._ser = serial.Serial(
            self.cfg.port,
            baudrate=self.cfg.baudrate,
            timeout=self.cfg.read_timeout_s,
        )
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
        self._ser = None

    def set_offset(self, theta_offset_rad: float) -> None:
        self.cfg.theta_offset_rad = float(theta_offset_rad)

    def get_theta(self) -> Tuple[Optional[float], float]:
        with self._lock:
            if not np.isfinite(self._theta):
                return None, float("inf")
            age = max(0.0, time.time() - self._t_last)
            return float(self._theta), age

    def _run(self) -> None:
        assert self._ser is not None
        while not self._stop.is_set():
            try:
                data = self._ser.read(11)
            except Exception:
                time.sleep(0.01)
                continue

            if len(data) != 11:
                continue
            if data[0] != 0x55:
                continue

            pkt_type = data[1]
            if pkt_type != 0x53:
                continue

            try:
                _, _, yaw_raw = struct.unpack("<hhh", data[2:8])
                yaw_deg = yaw_raw / (32768 / 180.0)
                yaw_rad = np.deg2rad(yaw_deg)

                theta = wrap_angle_rad(float(yaw_rad) + float(self.cfg.theta_offset_rad))

                with self._lock:
                    self._theta = theta
                    self._t_last = time.time()
            except Exception:
                continue


@dataclass
class UARTConfig:
    port: str = "/dev/ttyAMA2"
    baudrate: int = 115200
    write_timeout_s: float = 0.1
    inter_cmd_delay_s: float = 0.01


class WheelUART:
    """Sends left/right wheel speeds as L{:+0.3f} and R{:+0.3f}."""

    def __init__(self, cfg: UARTConfig):
        self.cfg = cfg
        self._ser = serial.Serial(
            self.cfg.port,
            baudrate=self.cfg.baudrate,
            timeout=1,
            write_timeout=self.cfg.write_timeout_s,
        )

    def close(self) -> None:
        try:
            self._ser.close()
        except Exception:
            pass

    def send_wheel_speeds(self, v_left: float, v_right: float) -> None:
        msgL = f"L{v_left:+0.3f}".encode("ascii")
        msgR = f"R{v_right:+0.3f}".encode("ascii")
        self._ser.write(msgL)
        time.sleep(self.cfg.inter_cmd_delay_s)
        self._ser.write(msgR)

    def stop(self) -> None:
        self.send_wheel_speeds(0.0, 0.0)


def vw_to_wheels(v: float, w: float, wheelbase_L: float):
    L = float(wheelbase_L)
    v_r = float(v) + 0.5 * L * float(w)
    v_l = float(v) - 0.5 * L * float(w)
    return v_l, v_r
