#!/usr/bin/env python3
"""
测试 MediaPipe 手势识别 (新API)
"""
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

# 创建 HandLandmarker
base_options = python.BaseOptions(model_asset_path='/tmp/hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

print("✅ MediaPipe HandLandmarker 初始化成功！")

# 21个手部关键点
landmark_names = [
    "WRIST", "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_MCP", "INDEX_PIP", "INDEX_DIP", "INDEX_TIP",
    "MIDDLE_MCP", "MIDDLE_PIP", "MIDDLE_DIP", "MIDDLE_TIP",
    "RING_MCP", "RING_PIP", "RING_DIP", "RING_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP"
]

print("\n📝 21个手部关键点索引:")
for i, name in enumerate(landmark_names):
    print(f"   {i:2d}: {name}")

print("\n✅ 环境验证完成！")
print(f"\nMediaPipe 版本: {mp.__version__}")
print("\n下一步：")
print("   1. 下载 NUS-II 数据集")
print("   2. 构建轻量化分类网络")
print("   3. 训练模型")
