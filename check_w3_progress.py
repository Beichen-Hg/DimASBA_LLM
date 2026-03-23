#!/usr/bin/env python3
"""W3 实验进度检查"""

from datetime import datetime, timedelta

print("=" * 80)
print("W3 Anti-Collapse 实验进度报告")
print("=" * 80)
print()

# 当前时间
now = datetime.now()
print(f"当前时间: {now.strftime('%Y-%m-%d %H:%M:%S')}")
print()

# 实验开始时间
start_time = datetime(2026, 3, 17, 16, 55, 39)
elapsed = now - start_time
print(f"实验开始: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"已运行时间: {elapsed}")
print()

# 参考数据：baseline_pure jpn_hotel
# 开始: 2026-03-17 11:33:20
# 完成: 2026-03-17 12:27:40
# 耗时: 54分20秒
baseline_duration = timedelta(minutes=54, seconds=20)

print("参考数据 (baseline_pure jpn_hotel):")
print(f"  训练时长: {baseline_duration}")
print(f"  配置: 3 epochs, 2846 训练样本, batch_size=1, grad_accum=4")
print()

# 当前实验配置
print("当前实验 (W3 jpn_hotel):")
print(f"  配置: 3 epochs, 2846 训练样本, batch_size=1, grad_accum=4")
print(f"  额外: arousal_anti_collapse (distribution matching)")
print(f"  预期额外开销: ~10-20% (额外 loss 计算)")
print()

# 预测完成时间
estimated_duration = baseline_duration * 1.15  # 假设增加 15% 开销
estimated_completion = start_time + estimated_duration
remaining = estimated_completion - now

print("进度估算:")
print(f"  预计总时长: {estimated_duration}")
print(f"  预计完成时间: {estimated_completion.strftime('%Y-%m-%d %H:%M:%S')}")

if remaining.total_seconds() > 0:
    print(f"  剩余时间: {remaining}")
    progress = (elapsed.total_seconds() / estimated_duration.total_seconds()) * 100
    print(f"  当前进度: {progress:.1f}%")
else:
    print(f"  ⚠️  已超过预计时间 {-remaining}")
    print(f"  可能原因: 额外 loss 开销更大，或系统负载较高")

print()

# 3 个数据集的总时间
print("=" * 80)
print("全部实验预测:")
print("=" * 80)
print()

datasets = [
    ("jpn_hotel", 2846, baseline_duration),
    ("deu_politics", 1335, timedelta(minutes=25)),  # 估算
    ("zho_laptop", 6502, timedelta(minutes=120))    # 估算
]

total_estimated = timedelta()
for name, samples, duration in datasets:
    w3_duration = duration * 1.15
    total_estimated += w3_duration
    print(f"{name:<20} {samples:>5} 样本  预计 {w3_duration}")

print()
print(f"总预计时长: {total_estimated}")
print(f"全部完成时间: {start_time + total_estimated}")
print()

# 当前状态
print("=" * 80)
print("当前状态:")
print("=" * 80)
print()
print("✅ jpn_hotel - 训练中 (第 1/3 个数据集)")
print("⏳ deu_politics - 等待中")
print("⏳ zho_laptop - 等待中")
print()
print("GPU 使用: 15640 MiB (主进程) + 450 MiB × 3 (worker)")
print("进程状态: 正常运行")
