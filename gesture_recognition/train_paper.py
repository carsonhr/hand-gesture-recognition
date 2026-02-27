"""
论文复现：融合多重轻量化策略及MediaPipe的实时手势识别方法
完整版 - 严格按论文框架实现

论文关键点：
1. MediaPipe 提取21个关键点3D坐标 (63维)
2. 3×3标准卷积层 → 特征映射
3. 3个HLU单元 (混合轻量化单元)
   - 深度可分离卷积 + 通道压缩 + 通道混洗
4. GAP → 全连接层 → Softmax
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


# ==================== MediaPipe 关键点提取器 ====================
class HandKeypointExtractor:
    """使用 MediaPipe 提取手部 21 个关键点的 3D 坐标"""
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,  # 静态图像模式，更适合处理图片数据集
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    
    def extract(self, image):
        """
        提取 21 个关键点的 3D 坐标
        返回: numpy array (63,) - 21个关键点 × 3坐标 (x, y, z)
        """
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


# ==================== 论文中的轻量化模型架构 ====================

def channel_shuffle(x, groups):
    """通道混洗操作"""
    batch_size, num_channels, height, width = x.size()
    channels_per_group = num_channels // groups
    
    # reshape
    x = x.view(batch_size, groups, channels_per_group, height, width)
    # transpose
    x = x.transpose(1, 2).contiguous()
    # flatten
    x = x.view(batch_size, -1, height, width)
    return x


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DepthwiseSeparableConv, self).__init__()
        # 深度卷积
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, 
                                   stride=stride, padding=padding, groups=in_channels, bias=False)
        # 逐点卷积
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class FireModule(nn.Module):
    """Fire 模块 - 实现通道压缩 (Squeeze & Expand)"""
    def __init__(self, in_channels, squeeze_channels, expand_channels):
        super(FireModule, self).__init__()
        # Squeeze 层 (1×1 卷积压缩通道)
        self.squeeze = nn.Conv2d(in_channels, squeeze_channels, 1)
        self.squeeze_bn = nn.BatchNorm2d(squeeze_channels)
        self.squeeze_relu = nn.ReLU(inplace=True)
        
        # Expand 层 (1×1 和 3×3 卷积)
        self.expand_1x1 = nn.Conv2d(squeeze_channels, expand_channels, 1)
        self.expand_1x1_bn = nn.BatchNorm2d(expand_channels)
        self.expand_1x1_relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        x = self.squeeze(x)
        x = self.squeeze_bn(x)
        x = self.squeeze_relu(x)
        
        out_1x1 = self.expand_1x1(x)
        out_1x1 = self.expand_1x1_bn(out_1x1)
        out_1x1 = self.expand_1x1_relu(out_1x1)
        
        return out_1x1


class HybridLightweightUnit(nn.Module):
    """
    混合轻量化单元 (HLU) - 论文核心创新
    
    结构:
    - 分支1: 1×1 卷积 (线性变换)
    - 分支2: 1×1 压缩 → 通道混洗 → 深度可分离卷积
    - 拼接 → 通道混洗
    """
    def __init__(self, in_channels, out_channels=None, squeeze_ratio=0.5):
        super(HybridLightweightUnit, self).__init__()
        
        if out_channels is None:
            out_channels = in_channels
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # 分支1: 简单的 1×1 卷积 (维度保持或变换)
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 分支2: 通道压缩 → 通道混洗 → 深度可分离卷积
        squeeze_channels = max(8, int(in_channels * squeeze_ratio))  # 至少8个通道
        
        self.branch2_squeeze = nn.Sequential(
            nn.Conv2d(in_channels, squeeze_channels, 1),
            nn.BatchNorm2d(squeeze_channels),
            nn.ReLU(inplace=True)
        )
        
        self.depthwise_sep = DepthwiseSeparableConv(squeeze_channels, out_channels)
        
        # 输出拼接后的 BatchNorm 和 ReLU
        self.bn_relu = nn.Sequential(
            nn.BatchNorm2d(out_channels * 2),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # 分支1
        branch1_out = self.branch1(x)
        
        # 分支2: 压缩 → 混洗 → 深度可分离
        branch2_out = self.branch2_squeeze(x)
        # 确保通道数足够进行混洗
        if branch2_out.shape[1] >= 4:
            branch2_out = channel_shuffle(branch2_out, groups=min(4, branch2_out.shape[1]//2))
        branch2_out = self.depthwise_sep(branch2_out)
        
        # 拼接
        out = torch.cat([branch1_out, branch2_out], dim=1)
        
        # 混洗
        if out.shape[1] >= 2:
            out = channel_shuffle(out, groups=min(2, out.shape[1]//2))
        
        # BN + ReLU
        out = self.bn_relu(out)
        
        return out


class LightweightGestureNetwork(nn.Module):
    """
    论文中的轻量化手势识别网络
    
    结构:
    - 输入: 63维关键点特征 (21×3)
    - reshape: (1, 1, 7, 9) 用于卷积
    - 3×3 标准卷积层
    - 3个 HLU 单元
    - GAP → 全连接 → Softmax
    """
    
    def __init__(self, num_classes=10, input_dim=63):
        super(LightweightGestureNetwork, self).__init__()
        
        # 将1D关键点转换为2D特征图 (7×9 = 63)
        
        # 步骤1: 3×3 标准卷积 (论文描述)
        # 将63维映射到更多通道
        self.initial_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # 步骤2: 3个 HLU 单元级联 (通道变化: 32 -> 32 -> 32 -> 32)
        self.hlu1 = HybridLightweightUnit(32, 32, squeeze_ratio=0.5)
        self.hlu2 = HybridLightweightUnit(64, 32, squeeze_ratio=0.5)  # 输入64(32*2), 输出32
        self.hlu3 = HybridLightweightUnit(64, 32, squeeze_ratio=0.5)  # 输入64, 输出32
        
        # 步骤3: 全局平均池化
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # 步骤4: 全连接分类器
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),  # 输入64(32*2 from hlu3 output), 输出32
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
        # 输入 x: (batch, 63)
        # 转换为 (batch, 1, 7, 9)
        batch_size = x.size(0)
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


# ==================== 数据集加载器 ====================
def find_image_folders(root_dir):
    """
    递归查找包含图片的文件夹
    适应不同数据集结构
    """
    valid_extensions = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
    
    folders = []
    for item in os.listdir(root_dir):
        item_path = os.path.join(root_dir, item)
        if os.path.isdir(item_path):
            # 检查是否包含图片
            images = [f for f in os.listdir(item_path) if f.lower().endswith(valid_extensions)]
            if images:
                folders.append(item_path)
            else:
                # 递归查找子目录
                sub_folders = find_image_folders(item_path)
                folders.extend(sub_folders)
    
    return sorted(folders)


def load_dataset_from_folder(root_dir, extractor, samples_per_class=None, max_total=5000):
    """
    从文件夹加载数据集
    自动适应不同目录结构:
    - ASL格式: root/A/*.jpg, root/B/*.jpg (每个类一个文件夹)
    - NUS格式: root/*.jpg 文件名格式 "a (1).jpg" 或 "a.jpg"
    """
    import re
    X, y = [], []
    
    # 检查目录结构
    items = os.listdir(root_dir)
    has_subdirs = any(os.path.isdir(os.path.join(root_dir, item)) for item in items)
    
    if has_subdirs:
        # ASL 格式: 每个类一个子文件夹
        class_folders = [os.path.join(root_dir, d) for d in items if os.path.isdir(os.path.join(root_dir, d))]
        class_folders = sorted(class_folders)
        classes = [os.path.basename(f) for f in class_folders]
        print(f"检测到子目录格式: {len(classes)} 个类别")
    else:
        # NUS-II 格式: 文件名包含类别 (a (1).jpg, a.jpg)
        # 使用正则表达式提取类别: "a (123).jpg" -> "a", "a.jpg" -> "a"
        pattern = re.compile(r'^([a-zA-Z])\s*(?:\(\d+\))?\.')
        classes_set = set()
        for item in items:
            if item.lower().endswith(('.jpg', '.jpeg', '.png')):
                m = pattern.match(item)
                if m:
                    classes_set.add(m.group(1))
        classes = sorted(list(classes_set))
        class_folders = None  # 使用 root_dir 作为统一目录
        print(f"检测到文件名格式: {len(classes)} 个类别 -> {classes}")
    
    print(f"类别: {classes}")
    
    total_processed = 0
    skip_count = 0
    
    for class_idx, class_name in enumerate(classes):
        if class_folders:
            # 子目录格式
            class_dir = os.path.join(root_dir, class_name)
            images = sorted([f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        else:
            # 文件名格式 (NUS-II): "a (1).jpg" 或 "a.jpg"
            class_dir = root_dir
            # 匹配 "class_name (数字).jpg" 或 "class_name.jpg"
            pattern = re.compile(rf'^{re.escape(class_name)}\s*(?:\(\d+\))?\.', re.IGNORECASE)
            images = sorted([f for f in items if pattern.match(f)])
        
        if samples_per_class:
            images = images[:samples_per_class]
        
        print(f"处理类别 '{class_name}': {len(images)} 图像")
        
        for img_name in images:
            if total_processed >= max_total:
                break
                
            img_path = os.path.join(class_dir, img_name)
            image = cv2.imread(img_path)
            
            if image is None:
                continue
            
            # 调整图像大小以加速处理
            image = cv2.resize(image, (224, 224))
            
            keypoints = extractor.extract(image)
            if keypoints is not None:
                X.append(keypoints)
                y.append(class_idx)
                total_processed += 1
            else:
                skip_count += 1
        
        if total_processed >= max_total:
            break
    
    print(f"加载完成: {len(X)} 样本, 跳过 {skip_count} 个 (无法检测到手)")
    
    return np.array(X), np.array(y), classes


class GestureDataset(Dataset):
    """手势数据集"""
    
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ==================== 训练和评估 ====================
def train_model(model, train_loader, criterion, optimizer, scheduler, epochs, device, verbose=True):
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
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f'  Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(train_loader):.4f}, Acc: {100.*correct/total:.2f}%')
    
    return model


def evaluate_model(model, test_loader, device='cpu'):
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
    
    return accuracy, f1, kappa, all_preds, all_labels


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def calculate_flops(model, input_dim=63):
    """估算 FLOPs"""
    flops = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            # output_height * output_width * kernel_height * kernel_width * in_channels * out_channels
            # 简化估算
            h = w = 7  # 假设
            flops += h * w * m.kernel_size[0] * m.kernel_size[1] * m.in_channels * m.out_channels
    for m in model.modules():
        if isinstance(m, nn.Linear):
            flops += m.in_features * m.out_features * 2
    return flops / 1e6  # MFLOPs


def get_model_size(model):
    """获取模型大小 (KB)"""
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / 1024


# ==================== 主函数 ====================
def main():
    print("="*70)
    print("论文复现：融合多重轻量化策略及MediaPipe的实时手势识别方法")
    print("模型: 3×3 Conv + 3×HLU + GAP + FC (按论文架构)")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 检查 MediaPipe
    print("\n检查 MediaPipe...")
    extractor = HandKeypointExtractor()
    print(f"  MediaPipe 版本: {mp.__version__}")
    print("  MediaPipe 手部检测器初始化成功!")
    
    # 数据集路径配置
    datasets_info = [
        # (数据集路径, 数据集名称, 最大样本数)
        ('datasets/NUS Hand Posture dataset-II/Hand Postures', 'NUS-II', 500),
        ('datasets/asl_alphabet_train/asl_alphabet_train', 'ASL Alphabet', 1000),
    ]
    
    results = []
    
    for dataset_path, dataset_name, max_samples in datasets_info:
        if not os.path.exists(dataset_path):
            print(f"\n跳过 {dataset_name}: 路径不存在")
            continue
            
        print(f"\n{'='*60}")
        print(f"数据集: {dataset_name}")
        print(f"路径: {dataset_path}")
        print(f"{'='*60}")
        
        # 提取特征
        print("提取关键点特征...")
        X, y, classes = load_dataset_from_folder(
            dataset_path, extractor, 
            samples_per_class=max_samples // len(os.listdir(dataset_path)) if os.path.exists(dataset_path) else 100,
            max_total=max_samples
        )
        
        if len(X) < 50:
            print(f"  样本太少，跳过")
            continue
        
        num_classes = len(classes)
        print(f"  有效样本: {len(X)}, 类别数: {num_classes}")
        
        # 划分数据集 (80% 训练, 20% 测试)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"  训练集: {len(X_train)}, 测试集: {len(X_test)}")
        
        # 创建数据加载器
        train_loader = DataLoader(GestureDataset(X_train, y_train), batch_size=32, shuffle=True)
        test_loader = DataLoader(GestureDataset(X_test, y_test), batch_size=32)
        
        # 创建模型
        model = LightweightGestureNetwork(num_classes=num_classes).to(device)
        
        params = count_parameters(model)
        flops = calculate_flops(model)
        size_kb = get_model_size(model)
        
        print(f"\n模型信息:")
        print(f"  参数量: {params:,} ({params/1024:.2f} KB)")
        print(f"  计算量: {flops:.2f} MFLOPs")
        print(f"  模型大小: {size_kb:.2f} KB")
        
        # 训练配置
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
        
        # 训练
        print("\n训练中...")
        model = train_model(model, train_loader, criterion, optimizer, scheduler, 
                          epochs=50, device=device, verbose=True)
        
        # 评估
        accuracy, f1, kappa, preds, labels = evaluate_model(model, test_loader, device)
        
        print(f"\n结果:")
        print(f"  准确率: {accuracy:.2f}%")
        print(f"  F1分数: {f1:.2f}%")
        print(f"  Kappa系数: {kappa:.4f}")
        
        results.append({
            'name': dataset_name,
            'num_classes': num_classes,
            'accuracy': accuracy,
            'f1': f1,
            'kappa': kappa,
            'params_kb': params/1024,
            'flops': flops,
            'size_kb': size_kb
        })
        
        # 保存模型
        os.makedirs('models', exist_ok=True)
        torch.save({
            'model_state_dict': model.state_dict(),
            'classes': classes,
            'num_classes': num_classes
        }, f'models/{dataset_name}_model.pth')
        print(f"  模型已保存到 models/{dataset_name}_model.pth")
    
    extractor.close()
    
    # 结果汇总
    if results:
        print("\n" + "="*70)
        print("实验结果汇总")
        print("="*70)
        
        print(f"\n{'数据集':<20} {'类别':>6} {'准确率':>10} {'F1':>10} {'Kappa':>10} {'参数量(KB)':>12} {'FLOPs':>10}")
        print("-"*90)
        
        for r in results:
            print(f"{r['name']:<20} {r['num_classes']:>6} {r['accuracy']:>10.2f} {r['f1']:>10.2f} {r['kappa']:>10.4f} {r['params_kb']:>12.2f} {r['flops']:>10.2f}")
        
        print("\n论文参考结果:")
        print("  - NUS-II: 97.08% 准确率, 41.23KB 参数, 0.21MFLOPs")
        print("  - ASL Alphabet: 98.88% 准确率")
    
    print("\n完成!")
    return results


if __name__ == "__main__":
    main()
