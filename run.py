import argparse
import subprocess
import glob
import os
import sys
import time
import re
import numpy as np
import torch
import gymnasium as gym
import ale_py

# Ensure we can import modules from the current directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rainbow_atari import NoisyDuelingDistributionalNetwork
from utils import NoopResetEnv, MaxAndSkipEnv, EpisodicLifeEnv, FireResetEnv, ClipRewardEnv
# Import agent for MuJoCo
from rpo_mujoco import Agent

def get_latest_checkpoint(env_name, algo_name, root_dir="ckpts"):
    """
    Finds the latest checkpoint for a given environment and algorithm.
    """
    search_patterns = []
    
    # Direct match in ckpts/
    search_patterns.append(os.path.join(root_dir, f"{env_name}__{algo_name}*"))
    
    # Match in subfolders (e.g. ALE/)
    if "/" in env_name:
        # ALE/Boxing-v5 -> ckpts/ALE/Boxing-v5__rainbow_atari...
        search_patterns.append(os.path.join(root_dir, env_name + f"__{algo_name}*"))
    else:
        # Try finding it in any subdirectory 1 level deep
        search_patterns.append(os.path.join(root_dir, "*", f"{env_name}__{algo_name}*"))

    candidates = []
    for pattern in search_patterns:
        candidates.extend(glob.glob(pattern))
    
    if not candidates:
        print(f"No checkpoint directories found for {env_name} with algorithm {algo_name}.")
        return None

    # Sort candidates by timestamp (last field)
    def extract_timestamp(path):
        try:
            return int(path.split("__")[-1])
        except (ValueError, IndexError):
            return 0
            
    latest_dir = sorted(candidates, key=extract_timestamp)[-1]
    print(f"Selected run directory: {latest_dir}")
    
    # Find best checkpoint file
    # Priorities: final_model.pth/pt > full_checkpoint.pth > checkpoint_X.pth (max X)
    priority_files = ["final.pth", "final.pt", "full_checkpoint.pth"]
    for f in priority_files:
        path = os.path.join(latest_dir, f)
        if os.path.exists(path):
            return path
            
    # Search for numeric checkpoints
    ckpts = glob.glob(os.path.join(latest_dir, "*"))
    # Filter valid extensions
    ckpts = [c for c in ckpts if c.endswith(('.pth', '.pt'))]
    
    def extract_step(path):
        base = os.path.basename(path)
        # Try finding "checkpoint_123"
        match = re.search(r'checkpoint_(\d+)', base)
        if match:
             return int(match.group(1))
        # Try simple numbers "123.pt"
        try:
             name = base.replace(".pt", "").replace(".pth", "")
             return int(name)
        except:
             return 0
             
    # Filter those that actually look like checkpoints (either contain 'checkpoint' or are pure numbers)
    valid_ckpts = []
    for c in ckpts:
        if "checkpoint" in c or extract_step(c) > 0:
            valid_ckpts.append(c)
            
    if valid_ckpts:
        latest_ckpt = sorted(valid_ckpts, key=extract_step)[-1]
        return latest_ckpt

    print(f"No suitable model files found in {latest_dir}")
    return None

def make_atari_env_eval(env_id, render_mode=None):
    env = gym.make(env_id, render_mode=render_mode, frameskip=1)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = NoopResetEnv(env, noop_max=30)
    env = MaxAndSkipEnv(env, skip=4)
    env = EpisodicLifeEnv(env)
    if "FIRE" in env.unwrapped.get_action_meanings():
        env = FireResetEnv(env)
    env = ClipRewardEnv(env)
    env = gym.wrappers.ResizeObservation(env, (84, 84))
    env = gym.wrappers.GrayScaleObservation(env)
    env = gym.wrappers.FrameStack(env, 4)
    return env

def make_mujoco_env_eval(env_id, gamma, render_mode=None):
    env = gym.make(env_id, render_mode=render_mode)
    env = gym.wrappers.FlattenObservation(env) 
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = gym.wrappers.ClipAction(env)
    env = gym.wrappers.NormalizeObservation(env)
    env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10))
    return env

def main():
    parser = argparse.ArgumentParser(description="Evaluate trained RL agents.")
    parser.add_argument("--env-name", "--env_name", type=str, dest="env_name", required=True, help="Environment name")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to specific checkpoint file (optional)")
    parser.add_argument("--no-render", action="store_true", help="Disable rendering")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to run")
    parser.add_argument("--seed", type=int, default=1, help="Random seed")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu/cuda)")
    
    args = parser.parse_args()
    
    env_name = args.env_name
    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    render_mode = "human" if not args.no_render else None
    
    # Atari Detection
    atari_games = [
        "Boxing", "Breakout", "Pong"
    ]
    
    normalized_name = env_name.replace("ALE/", "")
    base_name = normalized_name.split("-")[0].replace("NoFrameskip", "")
    is_atari = "NoFrameskip" in env_name or base_name in atari_games
    
    algo_name = "rainbow_atari" if is_atari else "rpo_mujoco"
    
    # Checkpoint
    ckpt_path = args.ckpt
    if not ckpt_path:
        ckpt_path = get_latest_checkpoint(env_name, algo_name)
    
    if not ckpt_path:
        print("ERROR: No checkpoint found! Train the model first or specify --ckpt.")
        sys.exit(1)
        
    print(f"Environment: {env_name}")
    print(f"Algorithm: {algo_name}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Device: {device}")
    
    # Setup
    if is_atari:
        env = make_atari_env_eval(env_name, render_mode=render_mode)
        
        # Monkey-patch environment to include 'single_action_space' and 'single_observation_space'
        # which are expected by the NoisyDuelingDistributionalNetwork (designed for vectorized envs)
        env.single_action_space = env.action_space
        env.single_observation_space = env.observation_space
        
        # Init Model
        # Need to know action space
        model = NoisyDuelingDistributionalNetwork(env, n_atoms=51, v_min=-10, v_max=10).to(device)
        
        # Load
        try:
            checkpoint = torch.load(ckpt_path, map_location=device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            else:
                model.load_state_dict(checkpoint)
        except Exception as e:
            print(f"Error loading model: {e}")
            sys.exit(1)
            
        model.eval()
        
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            done = False
            total_reward = 0
            
            while not done:
                obs_t = torch.Tensor(obs).unsqueeze(0).to(device)
                with torch.no_grad():
                    # Greedy action
                    pmfs = model(obs_t)
                    q_values = (pmfs * model.support).sum(dim=2)
                    action = torch.argmax(q_values, dim=1).item()
                
                obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total_reward += reward
                
                if render_mode == "human":
                   time.sleep(0.01)
            
            print(f"Episode {ep+1}: Reward = {total_reward}")
            
    else:
        # MuJoCo RPO
        env = make_mujoco_env_eval(env_name, gamma=0.99, render_mode=render_mode)
        
        # Monkey-patch environment to include 'single_action_space' and 'single_observation_space'
        # which are expected by the Agent (designed for vectorized envs)
        env.single_action_space = env.action_space
        env.single_observation_space = env.observation_space

        agent = Agent(env, rpo_alpha=0.2).to(device)
        # Usually eval is deterministic mean. Agent logic:
        # if action is None: action = probs.sample().
        # We need mean. 
        
        try:
            checkpoint = torch.load(ckpt_path, map_location=device)
            if isinstance(checkpoint, dict) and "agent" in checkpoint:
                agent.load_state_dict(checkpoint["agent"])
            elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                agent.load_state_dict(checkpoint["model_state_dict"])
            else:
                 agent.load_state_dict(checkpoint)
        except Exception as e:
            print(f"Error loading model: {e}")
            sys.exit(1)
            
        agent.eval()
        
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            done = False
            total_reward = 0
            
            while not done:
                obs_t = torch.Tensor(obs).unsqueeze(0).to(device)
                with torch.no_grad():
                    # For continuous control, use the mean
                    action_mean = agent.actor_mean(obs_t)
                    action = action_mean.cpu().numpy()[0]
                
                obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total_reward += reward
                
                if render_mode == "human":
                   time.sleep(0.01)

            print(f"Episode {ep+1}: Reward = {total_reward}")

    env.close()

if __name__ == "__main__":
    main()
