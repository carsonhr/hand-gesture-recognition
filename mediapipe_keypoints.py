#!/usr/bin/env python3
"""
MediaPipe 手势关键点提取示例
使用 MediaPipe 检测手部 21 个关键点
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os


# 下载模型（如果不存在）
MODEL_PATH = '/tmp/hand_landmarker.task'
if not os.path.exists(MODEL_PATH):
    print("下载 MediaPipe 模型...")
    import urllib.request
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print(f"模型已下载到: {MODEL_PATH}")


def create_detector():
    """创建手部关键点检测器"""
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        running_mode=vision.RunningMode.IMAGE
    )
    detector = vision.HandLandmarker.create_from_options(options)
    return detector


def extract_keypoints(detector, image_path):
    """
    从图像中提取 21 个手部关键点
    
    返回:
        keypoints: 63维向量 (21点 × 3坐标)
        或 None 如果检测失败
    """
    # 读取图像
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # BGR → RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 创建 MediaPipe 图像 (使用 mediapipe.Image)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    
    # 检测
    result = detector.detect(mp_image)
    
    # 检查结果
    if result is None or len(result.hand_landmarks) == 0:
        return None
    
    # 提取 21 个关键点坐标
    landmarks = result.hand_landmarks[0]
    
    keypoints = []
    for landmark in landmarks:
        # 归一化坐标 (0-1)
        keypoints.extend([landmark.x, landmark.y, landmark.z])
    
    return keypoints  # 63维


def visualize_keypoints(image_path, keypoints, output_path=None):
    """
    在图像上绘制关键点
    """
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    
    # 21个关键点连接顺序
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),  # 拇指
        (0, 5), (5, 6), (6, 7), (7, 8),  # 食指
        (0, 9), (9, 10), (10, 11), (11, 12),  # 中指
        (0, 13), (13, 14), (14, 15), (15, 16),  # 无名指
        (0, 17), (17, 18), (18, 19), (19, 20),  # 小指
        (5, 9), (9, 13), (13, 17)  # 手掌
    ]
    
    # 绘制连接线
    for i, j in connections:
        x1 = int(keypoints[i * 3] * w)
        y1 = int(keypoints[i * 3 + 1] * h)
        x2 = int(keypoints[j * 3] * w)
        y2 = int(keypoints[j * 3 + 1] * h)
        cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # 绘制关键点
    for i in range(21):
        x = int(keypoints[i * 3] * w)
        y = int(keypoints[i * 3 + 1] * h)
        cv2.circle(img, (x, y), 3, (0, 0, 255), -1)
        cv2.putText(img, str(i), (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    # 保存
    if output_path:
        cv2.imwrite(output_path, img)
        print(f"可视化图像已保存到: {output_path}")
    
    return img


# ============ 主程序 ============

if __name__ == "__main__":
    print("=" * 60)
    print("MediaPipe 手势关键点提取示例")
    print("=" * 60)
    
    # 1. 创建检测器
    print("\n[1] 创建手部关键点检测器...")
    detector = create_detector()
    print("✅ 检测器创建成功!")
    
    # 2. 测试单张图片
    print("\n[2] 测试单张图片...")
    
    # 使用数据集中的一张图片
    test_img = "/root/.openclaw/workspace/NUS Hand Posture dataset-II/Hand Postures/a (1).jpg"
    
    if os.path.exists(test_img):
        keypoints = extract_keypoints(detector, test_img)
        
        if keypoints:
            print(f"✅ 成功提取 {len(keypoints)} 维关键点")
            print(f"\n关键点数据 (前18维):")
            for i in range(6):
                print(f"  点{i}: x={keypoints[i*3]:.3f}, y={keypoints[i*3+1]:.3f}, z={keypoints[i*3+2]:.3f}")
            
            # 可视化
            visualize_keypoints(test_img, keypoints, "/root/.openclaw/workspace/keypoints_vis.jpg")
        else:
            print("❌ 未检测到手部关键点")
    else:
        print(f"测试图片不存在: {test_img}")
    
    # 3. 批量处理
    print("\n[3] 批量处理数据集...")
    data_dir = "/root/.openclaw/workspace/NUS Hand Posture dataset-II/Hand Postures"
    
    success_count = 0
    fail_count = 0
    
    # 只处理前10张
    import glob
    images = sorted(glob.glob(f"{data_dir}/*.jpg"))[:10]
    
    for img_path in images:
        kp = extract_keypoints(detector, img_path)
        if kp:
            success_count += 1
        else:
            fail_count += 1
    
    print(f"处理完成: 成功 {success_count}, 失败 {fail_count}")
    
    print("\n" + "=" * 60)
    print("✅ MediaPipe 关键点提取示例完成!")
    print("=" * 60)
