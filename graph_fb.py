import matplotlib.pyplot as plt

# 1. 准备数据
labels = ['微调前 (Baseline)', '微调后 (LoRA)']
values = [0.0251, 1.2520]
colors = ['#bdc3c7', '#3498db']  # 灰色 vs 蓝色

# 2. 设置绘图风格
plt.rcParams['font.sans-serif'] = ['SimHei']  # 支持中文显示
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('ggplot') # 使用带网格的简洁风格

fig, ax = plt.subplots(figsize=(8, 6))

# 3. 绘制柱状图 (设置较小的 width 值，并增加间隔)
bars = ax.bar(labels, values, color=colors, width=0.5)

# 4. 在柱子上方标注具体数值
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{height:.4f}',
            ha='center', va='bottom', fontsize=12, fontweight='bold')

# 5. 设置标题和轴标签
ax.set_title('Qwen2-VL 在 DeepFashion 数据集上的微调效果 (CIDEr)', fontsize=14, pad=20)
ax.set_ylabel('CIDEr 分数', fontsize=12)
ax.set_ylim(0, 1.7) # 稍微留出顶部空间

# 6. 装饰：添加一个简单的虚线连接，并标注提升倍数（放在图表上方更干净）
improvement = values[1] / values[0]
ax.text(0.5, 1.6, f'性能提升: {improvement:.1f} 倍', 
        ha='center', fontsize=12, color='#e74c3c', fontweight='bold',
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='#e74c3c', boxstyle='round,pad=0.5'))

# 7. 优化布局
plt.tight_layout()
plt.show()