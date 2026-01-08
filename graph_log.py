import json
import os
import matplotlib.pyplot as plt
import numpy as np

# ================= 配置区 =================
log_path = os.path.join('output', 'Qwen2-VL-2B-Instruct', 'v13-20260108-002452', 'logging.jsonl')

# 设置中文字体 (针对 Windows 系统)
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示问题
# =========================================

def parse_logs(path):
    steps, losses, accs = [], [], []
    if not os.path.exists(path):
        print(f"错误：找不到日志文件 {path}")
        return None, None, None

    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                data = json.loads(line)
                if 'loss' in data and 'global_step/max_steps' in data:
                    step_val = int(data['global_step/max_steps'].split('/')[0])
                    steps.append(step_val)
                    losses.append(float(data['loss']))
                    accs.append(float(data.get('token_acc', 0)))
            except:
                continue
    return steps, losses, accs

# 1. 读取数据
steps, losses, accs = parse_logs(log_path)

if steps:
    # 2. 创建画布 - 开启 constrained_layout 自动优化边距
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    # --- 左图：Loss 曲线 (带点折线图) ---
    ax1.plot(steps, losses, 
             color='#2c3e50',           # 深蓝色线
             linestyle='-',             # 实线
             linewidth=1.5,             # 线宽
             marker='o',                # 圆点标记
             markersize=4,              # 点的大小
             markerfacecolor='#e74c3c', # 点的内部颜色（红色）
             markeredgecolor='none',    # 去掉点边框
             label='Loss')
    
    ax1.set_title('训练损失 (Loss)', fontsize=14, fontweight='bold', pad=15)
    ax1.set_xlabel('Global Steps', fontsize=12)
    ax1.set_ylabel('Loss Value', fontsize=12)
    ax1.grid(True, linestyle=':', alpha=0.6)

    # --- 右图：Accuracy 曲线 (带点折线图) ---
    ax2.plot(steps, accs, 
             color='#2c3e50', 
             linestyle='-', 
             linewidth=1.5, 
             marker='o', 
             markersize=4, 
             markerfacecolor='#27ae60', # 点的内部颜色（绿色）
             markeredgecolor='none',
             label='Accuracy')
    
    ax2.set_title('训练准确率 (Token Acc)', fontsize=14, fontweight='bold', pad=15)
    ax2.set_xlabel('Global Steps', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_ylim(min(accs)-0.05, 1.0) # 保证上限到1.0
    ax2.grid(True, linestyle=':', alpha=0.6)

    # 3. 设置总标题 - 调整位置防止遮挡
    plt.suptitle('Qwen2-VL 微调实验训练过程', fontsize=16, fontweight='bold')

    # 4. 展示
    plt.show()
else:
    print("未解析到数据。")