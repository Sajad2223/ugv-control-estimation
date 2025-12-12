import json
import time
import os
import threading
import argparse  # <-- ADDED
from datetime import datetime, timezone
import paho.mqtt.client as mqtt

def load_cfg():
    host = os.getenv("HIVEMQ_HOST", "broker.hivemq.com").strip()
    user = os.getenv("HIVEMQ_USERNAME", "").strip()
    pwd  = os.getenv("HIVEMQ_PASSWORD", "").strip()
    topic = os.getenv("MQTT_TOPIC", "robot/goal").strip()   # keep default robot/goal
    qos = int(os.getenv("MQTT_QOS", "0"))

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

connected = threading.Event()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, default=2.0)
    ap.add_argument("--y", type=float, default=4.5)
    ap.add_argument("--theta", type=float, default=3.14)
    ap.add_argument("--topic", type=str, default=None, help="Override topic (default from MQTT_TOPIC or robot/goal)")
    args = ap.parse_args()

    host, port, tls, user, pwd, topic, qos = load_cfg()
    if args.topic:
        topic = args.topic  # <-- OPTIONAL override

    print(f"Sender config -> host={host} port={port} tls={tls} topic={topic} qos={qos}")

    client = mqtt.Client(client_id="goal-sender", protocol=mqtt.MQTTv311)  # <-- changed id (optional)
    client.enable_logger()

    def on_connect(c, userdata, flags, rc, *args_):
        print("on_connect rc =", rc)
        if rc == 0:
            connected.set()
        else:
            print("❌ Not connected (rc != 0). Check host/username/password/TLS.")

    client.on_connect = on_connect

    if tls:
        client.tls_set()
        client.username_pw_set(user, pwd)

    client.connect(host, port, keepalive=30)
    client.loop_start()

    if not connected.wait(timeout=10):
        raise RuntimeError("Could not connect within 10 seconds. (Firewall? wrong host? TLS/auth issue?)")

    # --------- ONLY REAL CHANGE: publish "goal" instead of "pose" ----------
    x, y, theta = 2.0, 4.5, 3.14

    payload = {"goal": [x, y, theta], "ts": datetime.now(timezone.utc).isoformat()}
    info = client.publish(topic, json.dumps(payload), qos=qos, retain=False)
    info.wait_for_publish()

    print(f"Published mid={info.mid} rc={info.rc} goal={payload['goal']}")
    client.loop_stop()
    client.disconnect()

if __name__ == "__main__":
    main()
