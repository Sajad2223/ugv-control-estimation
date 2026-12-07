# UGV Control and Estimation

Predictive control and state estimation for a ground robot receiving goals over MQTT. Model predictive control chooses the motion commands, moving-horizon estimation reconstructs the robot state, and barrier constraints represent obstacle clearance.

## Getting started

Use Python 3 with the listed numerical, MQTT and serial dependencies:

```sh
python -m pip install -r requirements.txt
```

Configure the robot and controller in `ugv_config.py` and the local broker settings used by `mqtt_goal.py`. Start the simulated-plant workflow with:

```sh
python main.py
```

The process waits for new goals after reaching its target. Stop it with Ctrl+C to save the run under `ugv_logs/`.

## Project structure

- `main.py`: simulated plant and control loop.
- `mpc_cbf.py` and `mhe.py`: predictive controller and state estimator.
- `mqtt_goal.py` and `MQTT_Sender.py`: goal communication.
- `main_hw.py` and `hw_io.py`: hardware loop and device interfaces.
- `ugv_config.py`: controller, robot and obstacle settings.
- `plot_ugv_logs.py`: plots from recorded runs.

The hardware entry point requires the matching robot, serial interfaces and commissioned motor controls. Keep device credentials and recorded logs local.
