#!/bin/bash
# 手势识别论文复现 - 环境安装脚本

echo "=== 论文复现：融合多重轻量化策略及 MediaPipe 的实时手势识别方法 ==="

# 1. 安装系统依赖
echo "[1/5] 安装系统依赖..."
sudo apt-get update
sudo apt-get install -y \
    python3-pip \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1

# 2. 安装 Python 依赖
echo "[2/5] 安装 Python 依赖..."
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip3 install opencv-python scipy scikit-learn
pip3 install mediapipe numpy pandas

# 3. 下载数据集
echo "[3/5] 下载数据集..."
mkdir -p datasets

# 下载 ASL Alphabet 数据集
if [ ! -d "datasets/asl_alphabet" ]; then
    echo "下载 ASL Alphabet (可能需要较长时间)..."
    # Kaggle 数据集需要登录，这里用替代方案
    echo "注意：请手动从以下链接下载数据集："
    echo "  ASL Alphabet: https://www.kaggle.com/datasets/grassknoted/asl-alphabet"
    echo "  NUS-II: http://www.comp.nus.edu.sg/~pratical/NUS-START-SET.zip"
fi

# 4. 创建训练目录
echo "[4/5] 创建项目目录..."
mkdir -p models results

# 5. 运行训练
echo "[5/5] 运行训练..."
python3 train.py

echo "=== 完成 ==="
