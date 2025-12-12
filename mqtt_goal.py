"""
mqtt_goal.py
Goal subscriber that stays alive and exposes "get_goal_if_new()" to the main loop.

- Topic: uses MQTT_TOPIC (default robot/goal) to match your sender/receiver style.
- Payload accepted:
    {"goal":[x,y,theta]}   (preferred)
    {"pose":[x,y,theta]}   (accepted for compatibility)
    {"x":x,"y":y,"theta":theta}
"""

from __future__ import annotations

import json
import os
import ssl
import threading
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import paho.mqtt.client as mqtt


@dataclass
class MqttCfg:
    host: str
    port: int
    tls: bool
    username: str
    password: str
    topic: str
    qos: int


def load_mqtt_cfg() -> MqttCfg:
    host = os.getenv("HIVEMQ_HOST", "broker.hivemq.com").strip()
    user = os.getenv("HIVEMQ_USERNAME", "").strip()
    pwd = os.getenv("HIVEMQ_PASSWORD", "").strip()

    # Match your scripts: MQTT_TOPIC is the topic env var
    topic = os.getenv("MQTT_TOPIC", "robot/goal").strip()
    qos = int(os.getenv("MQTT_QOS", "0"))

    # Same HiveMQ logic as your sender/receiver
    if host.endswith(".hivemq.cloud"):
        if not user or not pwd:
            # fallback to public broker if creds missing
            host, port, tls = "broker.hivemq.com", 1883, False
        else:
            port, tls = 8883, True
    else:
        port = int(os.getenv("MQTT_PORT", "1883"))
        tls = False

    return MqttCfg(host=host, port=port, tls=tls, username=user, password=pwd, topic=topic, qos=qos)


class MQTTGoalSubscriber:
    """
    Start once, keep listening forever. The main loop polls get_goal_if_new().
    """
    def __init__(self, default_goal: Optional[np.ndarray] = None, cfg: Optional[MqttCfg] = None):
        self.cfg = cfg or load_mqtt_cfg()
        self._lock = threading.Lock()
        self._goal = np.array(default_goal if default_goal is not None else [3.0, 2.0, 0.0], dtype=float).reshape(3)
        self._version = 0
        self._last_seen_version = 0

        self._connected = threading.Event()
        self._client = mqtt.Client(client_id="ugv-goal-sub", protocol=mqtt.MQTTv311)
        self._client.enable_logger()

        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message

        if self.cfg.tls:
            self._client.tls_set(
                cert_reqs=ssl.CERT_REQUIRED,
                tls_version=ssl.PROTOCOL_TLS_CLIENT,
            )
            self._client.tls_insecure_set(False)

        if self.cfg.username and self.cfg.password:
            self._client.username_pw_set(self.cfg.username, self.cfg.password)

    def start(self) -> None:
        self._client.connect(self.cfg.host, self.cfg.port, keepalive=30)
        self._client.loop_start()
        if not self._connected.wait(timeout=10):
            raise RuntimeError("MQTT subscriber could not connect within 10 seconds.")

    def stop(self) -> None:
        try:
            self._client.loop_stop()
        finally:
            try:
                self._client.disconnect()
            except Exception:
                pass

    def get_current_goal(self) -> np.ndarray:
        with self._lock:
            return self._goal.copy()

    def get_goal_if_new(self) -> Tuple[Optional[np.ndarray], bool]:
        """
        Returns (goal, True) once per new goal message.
        Otherwise returns (None, False).
        """
        with self._lock:
            if self._version != self._last_seen_version:
                self._last_seen_version = self._version
                return self._goal.copy(), True
        return None, False

    # ---------- callbacks ----------
    def _on_connect(self, client, userdata, flags, rc, *args):
        print(f"MQTT on_connect rc = {rc}")
        if rc == 0:
            self._connected.set()
            res, mid = client.subscribe(self.cfg.topic, qos=self.cfg.qos)
            print(f"Subscribed res={res} mid={mid} topic={self.cfg.topic}")
        else:
            print("❌ MQTT connect failed. Check host/port/TLS/creds.")

    def _on_message(self, client, userdata, msg):
        try:
            payload_str = msg.payload.decode("utf-8", errors="replace")
        except Exception:
            payload_str = str(msg.payload)

        try:
            data = json.loads(payload_str)
        except Exception as e:
            print(f"[MQTT] JSON parse failed: {e} | raw={payload_str}")
            return

        goal = None

        # Preferred: {"goal":[x,y,theta]}
        if isinstance(data, dict):
            if "goal" in data and isinstance(data["goal"], (list, tuple)) and len(data["goal"]) >= 2:
                g = data["goal"]
                th = float(g[2]) if len(g) >= 3 else 0.0
                goal = np.array([float(g[0]), float(g[1]), th], dtype=float)
            elif "pose" in data and isinstance(data["pose"], (list, tuple)) and len(data["pose"]) >= 2:
                g = data["pose"]
                th = float(g[2]) if len(g) >= 3 else 0.0
                goal = np.array([float(g[0]), float(g[1]), th], dtype=float)
            elif "x" in data and "y" in data:
                th = float(data.get("theta", 0.0))
                goal = np.array([float(data["x"]), float(data["y"]), th], dtype=float)

        if goal is None:
            print(f"[MQTT] Message received but no goal fields found. raw={payload_str}")
            return

        with self._lock:
            self._goal = goal.reshape(3)
            self._version += 1

        print(f"[MQTT] ✅ New goal received: {self._goal.tolist()}")
