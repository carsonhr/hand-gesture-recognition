"""
论文复现：完整训练版本
严格按照论文参数，不省略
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
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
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


# ==================== 模型架构 ====================
def channel_shuffle(x, groups):
    if groups <= 1:
        return x
    batch_size, num_channels, height, width = x.size()
    channels_per_group = num_channels // groups
    x = x.view(batch_size, groups, channels_per_group, height, width)
    x = x.transpose(1, 2).contiguous()
    x = x.view(batch_size, -1, height, width)
    return x


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, 
                                   stride=stride, padding=padding, groups=in_channels, bias=False)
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
    def __init__(self, in_channels, out_channels=None, squeeze_ratio=0.5):
        super(HybridLightweightUnit, self).__init__()
        
        if out_channels is None:
            out_channels = in_channels
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # 分支1
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 分支2
        squeeze_channels = max(8, int(in_channels * squeeze_ratio))
        self.branch2_squeeze = nn.Sequential(
            nn.Conv2d(in_channels, squeeze_channels, 1),
            nn.BatchNorm2d(squeeze_channels),
            nn.ReLU(inplace=True)
        )
        self.depthwise_sep = DepthwiseSeparableConv(squeeze_channels, out_channels)
        
        # 输出
        self.bn_relu = nn.Sequential(
            nn.BatchNorm2d(out_channels * 2),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        branch1_out = self.branch1(x)
        branch2_out = self.branch2_squeeze(x)
        if branch2_out.shape[1] >= 4:
            branch2_out = channel_shuffle(branch2_out, groups=min(4, branch2_out.shape[1]//2))
        branch2_out = self.depthwise_sep(branch2_out)
        out = torch.cat([branch1_out, branch2_out], dim=1)
        if out.shape[1] >= 2:
            out = channel_shuffle(out, groups=min(2, out.shape[1]//2))
        out = self.bn_relu(out)
        return out


class LightweightGestureNetwork(nn.Module):
    def __init__(self, num_classes=10, input_dim=63):
        super(LightweightGestureNetwork, self).__init__()
        
        # 3×3 标准卷积
        self.initial_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # 3个 HLU 单元
        self.hlu1 = HybridLightweightUnit(32, 32, squeeze_ratio=0.5)
        self.hlu2 = HybridLightweightUnit(64, 32, squeeze_ratio=0.5)
        self.hlu3 = HybridLightweightUnit(64, 32, squeeze_ratio=0.5)
        
        # GAP
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )
        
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
        batch_size = x.size(0)
        x = x.view(batch_size, 1, 7, 9)
        x = self.initial_conv(x)
        x = self.hlu1(x)
        x = self.hlu2(x)
        x = self.hlu3(x)
        x = self.gap(x)
        x = x.view(batch_size, -1)
        x = self.classifier(x)
        return x


# ==================== 数据加载 ====================
import re

def load_dataset_from_folder(root_dir, extractor, samples_per_class=None):
    X, y = [], []
    items = os.listdir(root_dir)
    has_subdirs = any(os.path.isdir(os.path.join(root_dir, item)) for item in items)
    
    if has_subdirs:
        class_folders = [os.path.join(root_dir, d) for d in items if os.path.isdir(os.path.join(root_dir, d))]
        class_folders = sorted(class_folders)
        classes = [os.path.basename(f) for f in class_folders]
    else:
        pattern = re.compile(r'^([a-zA-Z])\s*(?:\(\d+\))?\.')
        classes_set = set()
        for item in items:
            if item.lower().endswith(('.jpg', '.jpeg', '.png')):
                m = pattern.match(item)
                if m:
                    classes_set.add(m.group(1))
        classes = sorted(list(classes_set))
        class_folders = None
    
    print(f"类别数: {len(classes)}")
    
    total_processed = 0
    skip_count = 0
    
    for class_idx, class_name in enumerate(classes):
        if class_folders:
            class_dir = os.path.join(root_dir, class_name)
            images = sorted([f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        else:
            class_dir = root_dir
            pattern = re.compile(rf'^{re.escape(class_name)}\s*(?:\(\d+\))?\.', re.IGNORECASE)
            images = sorted([f for f in items if pattern.match(f)])
        
        if samples_per_class:
            images = images[:samples_per_class]
        
        if class_idx % 5 == 0:
            print(f"处理 {class_name}: {len(images)} 图像")
        
        for img_name in images:
            img_path = os.path.join(class_dir, img_name)
            image = cv2.imread(img_path)
            if image is None:
                continue
            image = cv2.resize(image, (224, 224))
            keypoints = extractor.extract(image)
            if keypoints is not None:
                X.append(keypoints)
                y.append(class_idx)
                total_processed += 1
            else:
                skip_count += 1
    
    print(f"加载完成: {len(X)} 样本, 跳过 {skip_count}")
    return np.array(X), np.array(y), classes


class GestureDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ==================== 训练 ====================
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
            print(f'  Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(train_loader):.4f}, Acc: {100.*correct/total:.2f}%')
    
    return model


def evaluate_model(model, test_loader, device, classes):
    model.eval()
    all_preds = []
    all_labels = []
    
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
    
    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    
    print(f"\n准确率: {accuracy:.2f}%")
    print(f"F1分数: {f1:.2f}%")
    print(f"Kappa系数: {kappa:.4f}")
    
    # 每类准确率
    print("\n每类准确率:")
    for i, cls in enumerate(classes):
        if i < len(cm):
            cls_acc = cm[i,i] / cm[i].sum() * 100 if cm[i].sum() > 0 else 0
            print(f"  {cls}: {cls_acc:.2f}%")
    
    return accuracy, f1, kappa, cm


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size(model):
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / 1024


# ==================== 主函数 ====================
def main():
    print("="*70)
    print("完整训练 - 论文复现")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    extractor = HandKeypointExtractor()
    print(f"MediaPipe: {mp.__version__}")
    
    # 数据集配置 - 使用完整数据
    datasets_info = [
        ('datasets/NUS Hand Posture dataset-II/Hand Postures', 'NUS-II'),
        ('datasets/asl_alphabet_train/asl_alphabet_train', 'ASL Alphabet'),
    ]
    
    results = []
    
    for dataset_path, dataset_name in datasets_info:
        if not os.path.exists(dataset_path):
            print(f"\n跳过 {dataset_name}: 路径不存在")
            continue
            
        print(f"\n{'='*60}")
        print(f"数据集: {dataset_name}")
        print(f"{'='*60}")
        
        # 完整数据加载
        print("加载数据...")
        X, y, classes = load_dataset_from_folder(dataset_path, extractor, samples_per_class=None)
        
        if len(X) < 50:
            print("样本太少，跳过")
            continue
        
        num_classes = len(classes)
        print(f"样本: {len(X)}, 类别: {num_classes}")
        
        # 划分数据 (80/20)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"训练: {len(X_train)}, 测试: {len(X_test)}")
        
        # 数据加载器
        train_loader = DataLoader(GestureDataset(X_train, y_train), batch_size=64, shuffle=True, num_workers=0)
        test_loader = DataLoader(GestureDataset(X_test, y_test), batch_size=64, num_workers=0)
        
        # 模型
        model = LightweightGestureNetwork(num_classes=num_classes).to(device)
        
        params = count_parameters(model)
        size_kb = get_model_size(model)
        
        print(f"\n模型: {params:,} 参数 ({params/1024:.2f} KB), 大小: {size_kb:.2f} KB")
        
        # 训练配置 - 论文参数
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
        
        # 训练 100 轮
        print("\n训练中 (100轮)...")
        model = train_model(model, train_loader, criterion, optimizer, scheduler, epochs=100, device=device)
        
        # 评估
        print("\n评估...")
        accuracy, f1, kappa, cm = evaluate_model(model, test_loader, device, classes)
        
        results.append({
            'name': dataset_name,
            'num_classes': num_classes,
            'accuracy': accuracy,
            'f1': f1,
            'kappa': kappa,
            'params_kb': params/1024,
            'size_kb': size_kb
        })
        
        # 保存模型
        os.makedirs('models', exist_ok=True)
        torch.save({
            'model_state_dict': model.state_dict(),
            'classes': classes,
            'num_classes': num_classes,
            'accuracy': accuracy
        }, f'models/{dataset_name}_full_model.pth')
        print(f"模型已保存")
    
    extractor.close()
    
    # 结果汇总
    if results:
        print("\n" + "="*70)
        print("实验结果")
        print("="*70)
        
        print(f"\n{'数据集':<20} {'类别':>6} {'准确率':>10} {'F1':>10} {'Kappa':>10} {'参数量(KB)':>12}")
        print("-"*75)
        
        for r in results:
            print(f"{r['name']:<20} {r['num_classes']:>6} {r['accuracy']:>10.2f} {r['f1']:>10.2f} {r['kappa']:>10.4f} {r['params_kb']:>12.2f}")
        
        print("\n论文参考:")
        print("  NUS-II: 97.08% 准确率, 41.23KB 参数")
        print("  ASL Alphabet: 98.88% 准确率")
    
    print("\n完成!")
    return results


if __name__ == "__main__":
    main()
