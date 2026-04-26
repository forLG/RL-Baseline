# Reinforcement Learning Project

This project implements **Rainbow** for Atari environments and **RPO (Robust Policy Optimization)** for MuJoCo environments.

## 1. Installation

### Step 1: Install Dependencies

Install all required Python packages using `pip`:

```bash
conda create -n rl python==3.10 -y
conda activate rl
pip install -r requirements.txt
```

> **NOTES**: To use Atari and Mujoco environments, you need to install the corresponding dependencies:
>
> - `gymnasium[atari]`
> - `gymnasium[mujoco]`
>
> which are included in the `requirements.txt` file.

## 2. Usage

The project provides a unified entry point `run.py` to **evaluate** trained agents. You can run experiments by specifying the environment name. The script automatically detects whether to use Rainbow (for Atari) or RPO (for MuJoCo), locates the latest checkpoint in the `ckpts/` folder, and renders the agent's performance.

### Evaluate Atari Agent (Rainbow)

```bash
python run.py --env_name BreakoutNoFrameskip-v4
```

or

```bash
python run.py --env_name ALE/Boxing-v5
```

### Evaluate MuJoCo Agent (RPO)

```bash
python run.py --env_name Humanoid-v4
```

**Note:** The script defaults to running 5 episodes with rendering enabled. You can customize this behavior:

- `--no-render`: Disable rendering (faster execution).
- `--episodes N`: Run for N episodes.
- `--ckpt PATH`: Manually specify a checkpoint file (overrides auto-detection).

### Training

You can directly run `dqn_atari.py` or `rainbow_atari.py` for training Atari agents, and `rpo_mujoco.py` for training MuJoCo agents, hyperparameters can be adjusted in the respective script files.

## 3. Project Structure

- `run.py`: Main entry point.
- `rainbow_atari.py`: Implementation of the Rainbow algorithm (C51, NoisyNet, Dueling, PER, Multi-step).
- `rpo_mujoco.py`: Implementation of Robust Policy Optimization (RPO) for continuous control.
- `utils.py`: Utility functions and classes used throughout the project.
- `results/`: Directory for my own experiment results and logs, for reference only.
- `ckpts/`: Checkpoints for saved models during training.
- `runs/`: Directory for storing TensorBoard logs and experiment results.
