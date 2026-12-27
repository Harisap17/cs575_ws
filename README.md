# cs575_ws
Cooperative payload transport using a humanoid and a quadruped robot.

## Clone Required Repositories
```bash
cd /path/to/cs575_ws/
mkdir external/ && cd external/
git clone https://github.com/NVlabs/GR00T-WholeBodyControl.git
git clone https://github.com/google-deepmind/mujoco_playground.git
```

## Setup Virtual Environment
Install [UV]() and then follow these instructions:
```bash
uv sync
```

## Run Simulation
Enter the `cs575_ws/coop_transport/` directory and run the following commands:
```bash
python scripts/view_mission.py
# or
python scripts/view_grasp_walk.py
```

or you can complicate your life and run these commands instead:
```bash
uv run --locked python scripts/verify_mission.py --render
# or
uv run --locked python verify_grasp_walk.py --render
```