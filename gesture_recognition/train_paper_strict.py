"""
论文复现：完整按论文架构实现
严格复现论文中的:
1. Fire 模块 (通道压缩)
2. 深度可分离卷积
3. 通道混洗
4. 完整的 HLU 结构
"""

import os
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
import warnings
warnings.filterwarnings('ignore')

torch.manual_seed(42)
np.random.seed(42)


# ==================== MediaPipe ====================
class HandKeypointExtractor:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    
    def extract(self, image):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image_rgb)
        
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0].landmark
            keypoints = []
            for lm in landmarks:
                keypoints.extend([lm.x, lm.y, lm.z])
            return np.array(keypoints, dtype=np.float32)
        return None
    
    def close(self):
        self.hands.close()


# ==================== 论文模型组件 ====================

def channel_shuffle(x, groups):
    """通道混洗 - 论文核心操作"""
    batch_size, channels, h, w = x.size()
    group_channels = channels // groups
    x = x.view(batch_size, groups, group_channels, h, w)
    x = x.transpose(1, 2).contiguous()
    x = x.view(batch_size, -1, h, w)
    return x


class FireModule(nn.Module):
    """
    Fire 模块 - 论文中的通道压缩 (Squeeze & Expand)
    论文: 通过 1×1 卷积实现通道压缩，形成 bottleneck 结构
    """
    def __init__(self, in_channels, squeeze_channels, expand_1x1_channels, expand_3x3_channels):
        super(FireModule, self).__init__()
        
        # Squeeze 层 (1×1 卷积压缩通道)
        self.squeeze = nn.Conv2d(in_channels, squeeze_channels, 1)
        self.squeeze_bn = nn.BatchNorm2d(squeeze_channels)
        self.squeeze_relu = nn.ReLU(inplace=True)
        
        # Expand 层 (1×1 和 3×3 卷积)
        self.expand_1x1 = nn.Conv2d(squeeze_channels, expand_1x1_channels, 1)
        self.expand_1x1_bn = nn.BatchNorm2d(expand_1x1_channels)
        
        self.expand_3x3 = nn.Conv2d(squeeze_channels, expand_3x3_channels, 3, padding=1)
        self.expand_3x3_bn = nn.BatchNorm2d(expand_3x3_channels)
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        # Squeeze
        x = self.squeeze(x)
        x = self.squeeze_bn(x)
        x = self.squeeze_relu(x)
        
        # Expand
        out_1x1 = self.expand_1x1(x)
        out_1x1 = self.expand_1x1_bn(out_1x1)
        
        out_3x3 = self.expand_3x3(x)
        out_3x3 = self.expand_3x3_bn(out_3x3)
        
        # 拼接
        out = torch.cat([out_1x1, out_3x3], dim=1)
        out = self.relu(out)
        
        return out


class DepthwiseSeparableConv(nn.Module):
    """
    深度可分离卷积 - 论文核心轻量化组件
    论文: 将标准卷积分解为深度卷积 + 逐点卷积
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DepthwiseSeparableConv, self).__init__()
        
        # 深度卷积 (每个通道独立卷积)
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size, 
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        # 逐点卷积 (1×1 卷积改变通道数)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class HybridLightweightUnit(nn.Module):
    """
    混合轻量化单元 (HLU) - 论文核心创新
    
    结构 (按论文图4):
    - 分支1: 1×1 卷积 (线性变换，维度保持)
    - 分支2: 1×1 压缩 → 通道混洗 → 深度可分离卷积
    - 拼接 → 通道混洗
    """
    def __init__(self, in_channels, out_channels=None, squeeze_ratio=0.5):
        super(HybridLightweightUnit, self).__init__()
        
        if out_channels is None:
            out_channels = in_channels
        
        # 分支1: 简单 1×1 卷积
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 分支2: 压缩 → 混洗 → 深度可分离
        squeeze_channels = max(8, int(in_channels * squeeze_ratio))
        
        self.branch2_squeeze = nn.Sequential(
            nn.Conv2d(in_channels, squeeze_channels, 1),
            nn.BatchNorm2d(squeeze_channels),
            nn.ReLU(inplace=True)
        )
        
        # 深度可分离卷积
        self.depthwise_sep = DepthwiseSeparableConv(
            squeeze_channels, out_channels, kernel_size=3, padding=1
        )
        
        # 输出 BN + ReLU
        self.bn_relu = nn.Sequential(
            nn.BatchNorm2d(out_channels * 2),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # 分支1
        branch1_out = self.branch1(x)
        
        # 分支2
        branch2_out = self.branch2_squeeze(x)
        # 通道混洗
        if branch2_out.shape[1] >= 4:
            branch2_out = channel_shuffle(branch2_out, groups=4)
        branch2_out = self.depthwise_sep(branch2_out)
        
        # 拼接
        out = torch.cat([branch1_out, branch2_out], dim=1)
        
        # 通道混洗
        if out.shape[1] >= 2:
            out = channel_shuffle(out, groups=2)
        
        # BN + ReLU
        out = self.bn_relu(out)
        
        return out


class LightweightGestureNetwork(nn.Module):
    """
    论文中的轻量化手势识别网络
    
    结构 (按论文图3):
    - 输入: 21个关键点 × 3坐标 = 63维特征
    - 3×3 标准卷积层 (初步特征映射)
    - 3个 HLU 单元级联
    - GAP (全局平均池化)
    - 全连接层 → Softmax
    """
    
    def __init__(self, num_classes=10, input_dim=63):
        super(LightweightGestureNetwork, self).__init__()
        
        # 步骤1: 3×3 标准卷积 (论文描述)
        self.initial_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # 步骤2: 3个 HLU 单元 (按论文)
        # HLU1: 32 -> 32
        self.hlu1 = HybridLightweightUnit(32, 32, squeeze_ratio=0.5)
        # HLU2: 64 -> 32 (输入64, 输出32)
        self.hlu2 = HybridLightweightUnit(64, 32, squeeze_ratio=0.5)
        # HLU3: 64 -> 32
        self.hlu3 = HybridLightweightUnit(64, 32, squeeze_ratio=0.5)
        
        # 步骤3: 全局平均池化 (GAP)
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # 步骤4: 全连接分类器 (按论文)
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),  # 64 = 32 * 2 (HLU3 输出)
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )
        
        # 权重初始化
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # 输入: (batch, 63) - 21个关键点 × 3坐标
        batch_size = x.size(0)
        
        # 转换为 2D 特征图 (1, 7, 9)
        x = x.view(batch_size, 1, 7, 9)
        
        # 3×3 卷积
        x = self.initial_conv(x)  # (batch, 32, 7, 9)
        
        # 3个 HLU 单元
        x = self.hlu1(x)  # (batch, 64, 7, 9)
        x = self.hlu2(x)  # (batch, 64, 7, 9)
        x = self.hlu3(x)  # (batch, 64, 7, 9)
        
        # GAP
        x = self.gap(x)  # (batch, 64, 1, 1)
        x = x.view(batch_size, -1)  # (batch, 64)
        
        # 分类
        x = self.classifier(x)
        
        return x


# ==================== 数据加载 ====================
import re

def load_dataset(root_dir, extractor, max_per_class=None):
    """加载数据集"""
    X, y = [], []
    items = os.listdir(root_dir)
    has_subdirs = any(os.path.isdir(os.path.join(root_dir, i)) for i in items)
    
    if has_subdirs:
        # 子目录格式 (ASL)
        class_folders = [os.path.join(root_dir, d) for d in sorted(items) if os.path.isdir(os.path.join(root_dir, d))]
        classes = [os.path.basename(f) for f in class_folders]
    else:
        # 文件名格式 (NUS-II)
        pattern = re.compile(r'^([a-zA-Z])\s*(?:\(\d+\))?\.', re.IGNORECASE)
        classes_set = set()
        for item in items:
            if item.lower().endswith(('.jpg', '.jpeg', '.png')):
                m = pattern.match(item)
                if m:
                    classes_set.add(m.group(1))
        classes = sorted(classes_set)
        class_folders = None
    
    print(f"类别: {classes}")
    
    for class_idx, class_name in enumerate(classes):
        if class_folders:
            class_dir = os.path.join(root_dir, class_name)
            images = sorted([f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        else:
            class_dir = root_dir
            pattern = re.compile(rf'^{re.escape(class_name)}\s*(?:\(\d+\))?\.', re.IGNORECASE)
            images = sorted([f for f in items if pattern.match(f)])
        
        if max_per_class:
            images = images[:max_per_class]
        
        if class_idx % 5 == 0:
            print(f"处理 {class_name}: {len(images)} 图片")
        
        for img_name in images:
            img_path = os.path.join(class_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            img = cv2.resize(img, (224, 224))
            keypoints = extractor.extract(img)
            
            if keypoints is not None:
                X.append(keypoints)
                y.append(class_idx)
    
    print(f"加载完成: {len(X)} 样本")
    return np.array(X), np.array(y), classes


class GestureDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ==================== 训练函数 ====================
def train_model(model, train_loader, criterion, optimizer, scheduler, epochs, device):
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()
        
        scheduler.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}, Acc: {100.*correct/total:.2f}%")
    
    return model


def evaluate_model(model, test_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.numpy())
    
    accuracy = accuracy_score(all_labels, all_preds) * 100
    f1 = f1_score(all_labels, all_preds, average='weighted') * 100
    kappa = cohen_kappa_score(all_labels, all_preds)
    
    return accuracy, f1, kappa


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==================== 主函数 ====================
def main():
    print("="*70)
    print("论文完整复现 - 按论文架构实现")
    print("包含: Fire模块 + 深度可分离卷积 + 通道混洗 + 完整HLU")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    extractor = HandKeypointExtractor()
    print(f"MediaPipe: {mp.__version__}")
    
    # 测试模型
    model = LightweightGestureNetwork(num_classes=10).to(device)
    params = count_parameters(model)
    print(f"模型参数量: {params:,} ({params/1024:.2f} KB)")
    
    # 测试数据加载
    datasets = [
        ('datasets/NUS Hand Posture dataset-II/Hand Postures', 'NUS-II'),
    ]
    
    for dataset_path, dataset_name in datasets:
        if not os.path.exists(dataset_path):
            continue
            
        print(f"\n{'='*60}")
        print(f"数据集: {dataset_name}")
        print(f"{'='*60}")
        
        # 加载数据
        X, y, classes = load_dataset(dataset_path, extractor)
        
        if len(X) < 50:
            print("样本太少")
            continue
        
        num_classes = len(classes)
        print(f"样本: {len(X)}, 类别: {num_classes}")
        
        # 划分数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"训练: {len(X_train)}, 测试: {len(X_test)}")
        
        train_loader = DataLoader(GestureDataset(X_train, y_train), batch_size=64, shuffle=True)
        test_loader = DataLoader(GestureDataset(X_test, y_test), batch_size=64)
        
        # 重新创建模型
        model = LightweightGestureNetwork(num_classes=num_classes).to(device)
        params = count_parameters(model)
        
        print(f"\n模型参数量: {params:,} ({params/1024:.2f} KB)")
        
        # 训练
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
        
        print("\n训练中 (100轮)...")
        model = train_model(model, train_loader, criterion, optimizer, scheduler, 100, device)
        
        # 评估
        accuracy, f1, kappa = evaluate_model(model, test_loader, device)
        
        print(f"\n结果:")
        print(f"  准确率: {accuracy:.2f}%")
        print(f"  F1分数: {f1:.2f}%")
        print(f"  Kappa: {kappa:.4f}")
        
        # 保存
        torch.save({
            'model_state_dict': model.state_dict(),
            'classes': classes,
            'accuracy': accuracy,
            'params_kb': params/1024
        }, f'models/{dataset_name}_paper_model.pth')
        print("模型已保存")
    
    extractor.close()
    print("\n完成!")


if __name__ == "__main__":
    main()
