# 手势识别 - 论文复现

基于论文《融合多重轻量化策略及MediaPipe的实时手势识别方法》的手势识别系统复现。

## 论文信息

- **标题**: 融合多重轻量化策略及MediaPipe的实时手势识别方法
- **作者**: 贺伟华，马俊海，鲍学亮，马静，杨光
- **来源**: 计算机工程与应用
- **数据集**: NUS-II, ASL Alphabet

## 项目结构

```
gesture_recognition/
├── train_paper_strict.py   # 按论文架构实现的训练代码
├── train_paper.py          # 论文复现版本
├── train_full.py           # 完整训练版本
├── train_complete.py        # 完整版
├── train_simple.py         # 简化版
├── train.py                # 基础版
├── utils/                  # 工具函数
├── models/                 # 训练好的模型
├── datasets/               # 数据集
└── 论文.pdf              # 原论文
```

## 环境依赖

```bash
pip install torch opencv-python mediapipe numpy scikit-learn
```

## 使用方法

### 1. 训练模型

```bash
python train_paper_strict.py
```

### 2. 测试模型

```python
import torch
model = torch.load('models/NUS-II_paper_model.pth')
```

## 实验结果

| 数据集 | 论文准确率 | 复现准确率 |
|--------|------------|-------------|
| NUS-II | 97.08% | 99.44% |

## 模型架构

- MediaPipe 21点关键点提取
- 3×3 标准卷积
- 3个 HLU (Hybrid Lightweight Unit)
  - Fire 模块 (通道压缩)
  - 深度可分离卷积
  - 通道混洗
- GAP + 全连接层

## License

MIT
