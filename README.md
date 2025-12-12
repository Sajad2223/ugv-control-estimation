# MPC_MHE_CBF-for-UGV-with-MQTT

This project demonstrates a mobile robot (UGV) stack that combines
Model Predictive Control (MPC) with Control Barrier Functions (CBF)
and a Moving Horizon Estimator (MHE). Goals can be updated live over
MQTT, making it easy to steer the robot remotely while logs are
captured for offline analysis.

## Repository structure
- **main.py** – Pure Python simulation loop that ties together the
  controller, estimator and MQTT goal subscriber. It logs states and
  controls to `ugv_logs/`.
- **main_hw.py** – Hardware-oriented entry point that uses the same
  control pipeline but interfaces with the UGV through `hw_io.py`.
- **mpc_cbf.py** – MPC controller with CBF constraints to keep the robot
  safe around circular obstacles.
- **mhe.py** – Moving Horizon Estimator used to fuse noisy measurements
  into a filtered state estimate.
- **mqtt_goal.py** – MQTT subscriber that listens for new goals and
  exposes them to the control loop. Supports JSON payloads containing
  `goal`, `pose`, or individual `x/y/theta` fields.
- **MQTT_Sender.py** – Simple publisher for testing goal updates from
  another terminal or machine.
- **ugv_config.py** – Central configuration for controller timing,
  limits, goal tolerances, and obstacle definitions.
- **utils.py** – Shared numerical helpers.
- **plot_ugv_logs.py** – Convenience script to visualize logged
  trajectories and control histories.

## Prerequisites
- Python 3.8+
- Core dependencies: `numpy`, `paho-mqtt`, and plotting libraries used in
  `plot_ugv_logs.py` (e.g., `matplotlib`). Install them with:

  ```bash
  pip install -r requirements.txt  # if available
  # or
  pip install numpy paho-mqtt matplotlib
  ```

## Running the simulation
1. Start the closed-loop simulation with MQTT goal updates:

   ```bash
   python main.py
   ```

   The script spawns a log directory like `ugv_logs/2024-01-01_12-00-00`
   containing `states.csv` and `controls.csv` snapshots of the run.

2. (Optional) Update goals via MQTT while the simulation is running:
   - Set broker variables such as `HIVEMQ_HOST`, `HIVEMQ_USERNAME`,
     `HIVEMQ_PASSWORD`, `MQTT_TOPIC` (default `robot/goal`), and
     `MQTT_QOS`.
   - Publish messages that include a goal, for example:

     ```json
     {"goal": [1.5, 0.5, 0.0]}
     {"pose": [2.0, 1.0, 0.0]}
     {"x": 1.0, "y": 0.0, "theta": 0.0}
     ```

## Running on hardware
1. Ensure your platform-specific IO bindings in `hw_io.py` are configured
   (e.g., wheel encoder topics, motor command interfaces, sensor inputs).
2. Launch the hardware loop:

   ```bash
   python main_hw.py
   ```

   This uses the same MPC/CBF/MHE stack as the simulation but pulls
   measurements from real sensors.

## Visualizing logs
After a run, generate quick plots of state and control history:

```bash
python plot_ugv_logs.py ugv_logs/<timestamp>
```

This script reads `states.csv` and `controls.csv` from the provided log
folder and saves figures alongside the data.

## MQTT goal publishing helper
To push a goal from another shell or machine, run the included publisher
pointing at the same broker and topic:

```bash
python MQTT_Sender.py --host <broker> --topic robot/goal --goal "1.0 0.5 0.0"
```

Adjust `--port`, `--tls`, `--username`, and `--password` flags to match
your broker settings.
