import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import numpy as np

# --- 配置区域 ---
# 平滑系数 (0-1)，越大越平滑
SMOOTHING_WEIGHT = 0.95
# 寻找 run 的根目录列表
SEARCH_DIRS = ["runs", "runs/ALE"]
# 默认读取的指标 tag
DEFAULT_TAG = "charts/episodic_return"

def smooth(scalars, weight=SMOOTHING_WEIGHT):
    """
    EMA 平滑函数
    """
    last = scalars[0]
    smoothed = []
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed

def find_run_path(keywords):
    """
    根据关键词在 SEARCH_DIRS 中寻找匹配的最新 run 目录
    keywords: list of str, e.g. ["Breakout", "rainbow"]
    """
    candidates = []
    for root_dir in SEARCH_DIRS:
        if not os.path.exists(root_dir):
            continue
        
        for dirname in os.listdir(root_dir):
            full_path = os.path.join(root_dir, dirname)
            if not os.path.isdir(full_path):
                continue
            
            # Check if all keywords are in darkness
            match = True
            for kw in keywords:
                if kw.lower() not in dirname.lower():
                    match = False
                    break
            
            if match:
                candidates.append(full_path)
    
    if not candidates:
        print(f"Warning: No runs found matching keywords: {keywords}")
        return None
    
    # Sort by creation time (or name which usually contains timestamp) to get the latest
    candidates.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    best_match = candidates[0]
    print(f"Found run for {keywords}: {best_match}")
    return best_match

def load_event_data(run_dir, tag=DEFAULT_TAG):
    """
    读取指定目录下的 event file 并提取 scalar 数据
    """
    event_files = glob.glob(os.path.join(run_dir, "events.out.tfevents.*"))
    if not event_files:
        print(f"No event file found in {run_dir}")
        return None

    # Load the most recent event file if multiple exist
    event_file = max(event_files, key=os.path.getmtime)
    
    ea = EventAccumulator(event_file)
    ea.Reload()

    if tag not in ea.Tags()['scalars']:
        print(f"Tag '{tag}' not found in {run_dir}. Available tags: {ea.Tags()['scalars']}")
        return None

    events = ea.Scalars(tag)
    steps = [e.step for e in events]
    values = [e.value for e in events]
    
    return pd.DataFrame({"step": steps, "value": values})

def plot_comparison(config_list, title, output_filename=None):
    """
    绘图主函数
    config_list: list of dict, e.g. [{"keywords": ["Breakout", "rainbow"], "label": "Rainbow"}]
    """
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    # 使用 seaborn 的 color_palette 生成颜色，确保不同线条颜色区分度高
    # "tab10" 是 matplotlib 默认的高对比度调色板，适合多条曲线
    colors = sns.color_palette("tab10", n_colors=max(1, len(config_list)))

    has_data = False
    
    for i, config in enumerate(config_list):
        if "path" in config:
            run_path = config["path"]
        else:
            run_path = find_run_path(config["keywords"])
            
        if not run_path:
            continue
            
        df = load_event_data(run_path)
        if df is None:
            continue
            
        # Apply smoothing
        df["smoothed_value"] = smooth(df["value"])
        
        # 获取当前实验对应的颜色
        color = colors[i % len(colors)]

        # Plot
        # 使用平滑曲线，指定颜色
        plt.plot(df["step"], df["smoothed_value"], label=config["label"], linewidth=2.5, color=color)
        # 可选：绘制原始数据的浅色背景，使用相同颜色但降低透明度
        # alpha 设为 0.15 让背景更淡，不抢占主线视觉
        plt.plot(df["step"], df["value"], alpha=0.15, linewidth=1, color=color)
        
        has_data = True

    if not has_data:
        print("No data available to plot.")
        return

    plt.title(title, fontsize=16)
    plt.xlabel("Steps", fontsize=12)
    plt.ylabel("Episodic Return", fontsize=12)
    plt.legend(fontsize=12)
    plt.tight_layout()
    
    if output_filename:
        plt.savefig(output_filename, dpi=300)
        print(f"Saved plot to {output_filename}")
    else:
        plt.show()
    plt.close()

if __name__ == "__main__":
    # =========================================================================
    # 实验 1: 鲁棒性分析 (Robustness Analysis) - v4 vs v5
    # 环境: Boxing, Breakout, Pong
    # 算法: Rainbow
    # =========================================================================
    
    # 1.1 Boxing
    exp1_boxing = [
        {"keywords": ["BoxingNoFrameskip-v4", "rainbow"], "label": "Rainbow (v4 - Deterministic)"},
        {"keywords": ["Boxing-v5", "rainbow"], "label": "Rainbow (v5 - Sticky Actions)"},
    ]
    plot_comparison(exp1_boxing, "Robustness: Rainbow on Boxing (v4 vs v5)", "robustness_boxing.png")

    # 1.2 Breakout (已有的例子)
    exp1_breakout = [
        {"keywords": ["BreakoutNoFrameskip-v4", "rainbow"], "label": "Rainbow (v4 - Deterministic)"},
        {"keywords": ["Breakout-v5", "rainbow"], "label": "Rainbow (v5 - Sticky Actions)"},
    ]
    plot_comparison(exp1_breakout, "Robustness: Rainbow on Breakout (v4 vs v5)", "robustness_breakout.png")

    # 1.3 Pong
    exp1_pong = [
        {"keywords": ["PongNoFrameskip-v4", "rainbow"], "label": "Rainbow (v4 - Deterministic)"},
        {"keywords": ["Pong-v5", "rainbow"], "label": "Rainbow (v5 - Sticky Actions)"},
    ]
    plot_comparison(exp1_pong, "Robustness: Rainbow on Pong (v4 vs v5)", "robustness_pong.png")


    # =========================================================================
    # 实验 2: 算法对比 (Rainbow vs DQN) - All on v5
    # 环境: Boxing, Breakout, Pong
    # =========================================================================

    # 2.1 Boxing
    exp2_boxing = [
        {"keywords": ["Boxing-v5", "rainbow"], "label": "Rainbow"},
        {"keywords": ["Boxing-v5", "dqn"], "label": "DQN"},
    ]
    plot_comparison(exp2_boxing, "Algorithm: Rainbow vs DQN on Boxing-v5", "rainbow_vs_dqn_boxing.png")

    # 2.2 Breakout
    exp2_breakout = [
        {"keywords": ["Breakout-v5", "rainbow"], "label": "Rainbow"},
        {"keywords": ["Breakout-v5", "dqn"], "label": "DQN"},
    ]
    plot_comparison(exp2_breakout, "Algorithm: Rainbow vs DQN on Breakout-v5", "rainbow_vs_dqn_breakout.png")

    # 2.3 Pong
    exp2_pong = [
        {"keywords": ["Pong-v5", "rainbow"], "label": "Rainbow"},
        {"keywords": ["Pong-v5", "dqn"], "label": "DQN"},
    ]
    plot_comparison(exp2_pong, "Algorithm: Rainbow vs DQN on Pong-v5", "rainbow_vs_dqn_pong.png")


    # =========================================================================
    # 实验 3: RPO 参数敏感度对比 (RPO vs PPO / Alpha comparison)
    # 环境: HalfCheetah-v4, Humanoid-v4
    # 参数: alpha = 0 (PPO), 0.2, 0.5
    # 注意: 这里使用时间戳关键词区分不同的运行。你需要根据实际运行顺序调整 Label。
    # 假设顺序是 [时间戳1, 时间戳2, 时间戳3] 对应 [alpha=0, alpha=0.2, alpha=0.5]
    # 请根据您的实验记录检查时间戳，并修改下方的 "label" 字段。
    # =========================================================================

    # 3.1 HalfCheetah
    # 目录下检测到的时间戳: 1766465905, 1768131003, 1768228027
    exp3_halfcheetah = [
        {"keywords": ["HalfCheetah", "1766465905"], "label": "RPO (alpha=0.5)"},
        {"keywords": ["HalfCheetah", "1768228027"], "label": "RPO (alpha=0.2)"},
        {"keywords": ["HalfCheetah", "1768131003"], "label": "PPO (alpha=0)"},
    ]
    plot_comparison(exp3_halfcheetah, "Policy Eval: RPO Alpha Comparison on HalfCheetah", "rpo_alpha_halfcheetah.png")

    # 3.2 Humanoid
    # 目录下检测到的时间戳: 1766484172, 1768153263, 1768274484
    exp3_humanoid = [
        {"keywords": ["Humanoid", "1766484172"], "label": "RPO (alpha=0.5)"},
        {"keywords": ["Humanoid", "1768274484"], "label": "RPO (alpha=0.2)"},
        {"keywords": ["Humanoid", "1768153263"], "label": "PPO (alpha=0)"},
    ]
    plot_comparison(exp3_humanoid, "Policy Eval: RPO Alpha Comparison on Humanoid", "rpo_alpha_humanoid.png")
