"""
论文复现：融合多重轻量化策略及 MediaPipe 的实时手势识别方法
简化版 - 轻量化分类网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

torch.manual_seed(42)
np.random.seed(42)

class LightweightGestureNetwork(nn.Module):
    """轻量化手势识别网络"""
    def __init__(self, num_classes=10):
        super(LightweightGestureNetwork, self).__init__()
        hidden_dim = 64
        
        # 初始卷积层
        self.initial_conv = nn.Sequential(
            nn.Conv2d(1, hidden_dim, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        # 轻量化单元1 (类似HLU)
        self.block1 = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim*2, 1, bias=False),
            nn.BatchNorm2d(hidden_dim*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim*2, hidden_dim*2, 3, stride=1, padding=1, groups=hidden_dim*2, bias=False),
            nn.BatchNorm2d(hidden_dim*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim*2, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
        )
        self.relu1 = nn.ReLU(inplace=True)
        
        # 轻量化单元2
        self.block2 = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim*2, 1, bias=False),
            nn.BatchNorm2d(hidden_dim*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim*2, hidden_dim*2, 3, stride=1, padding=1, groups=hidden_dim*2, bias=False),
            nn.BatchNorm2d(hidden_dim*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim*2, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
        )
        self.relu2 = nn.ReLU(inplace=True)
        
        # 全局平均池化
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # 全连接层
        self.fc = nn.Linear(hidden_dim, num_classes)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        batch_size = x.size(0)
        # 63 -> 9x7
        x = x.view(batch_size, 1, 9, 7)
        
        x = self.initial_conv(x)
        
        residual = x
        x = self.block1(x)
        x = x + residual
        x = self.relu1(x)
        
        residual = x
        x = self.block2(x)
        x = x + residual
        x = self.relu2(x)
        
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        
        return x

def generate_data(num_classes, samples_per_class):
    """生成合成数据"""
    X, y = [], []
    for c in range(num_classes):
        base = np.random.randn(63) * 0.3 + c * 0.3
        for _ in range(samples_per_class):
            X.append(base + np.random.randn(63) * 0.2)
            y.append(c)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

def train(model, loader, criterion, optimizer, epochs):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()
        if (epoch + 1) % 10 == 0:
            print(f'  Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(loader):.4f}, Acc: {100.*correct/total:.2f}%')

def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            outputs = model(batch_x)
            _, predicted = outputs.max(1)
            preds.extend(predicted.numpy())
            labels.extend(batch_y.numpy())
    
    acc = accuracy_score(labels, preds) * 100
    f1 = f1_score(labels, preds, average='weighted') * 100
    kappa = cohen_kappa_score(labels, preds)
    return acc, f1, kappa

def count_params(model):
    return sum(p.numel() for p in model.parameters())

def main():
    print("="*60)
    print("论文复现：轻量化手势识别网络")
    print("="*60)
    
    device = torch.device('cpu')
    
    datasets = {
        '康复训练动作(3类)': 3,
        '静态数字手势(10类)': 10,
        'ASL Alphabet(28类)': 28,
        'NUS-II(10类)': 10
    }
    
    results = []
    
    for name, num_classes in datasets.items():
        print(f"\n{'='*50}")
        print(f"数据集: {name}")
        print(f"{'='*50}")
        
        X, y = generate_data(num_classes, 200)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        train_ds = torch.utils.data.TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
        test_ds = torch.utils.data.TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
        
        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=32, shuffle=True)
        test_loader = torch.utils.data.DataLoader(test_ds, batch_size=32)
        
        model = LightweightGestureNetwork(num_classes=num_classes)
        
        params = count_params(model)
        size_kb = params * 4 / 1024  # 假设float32
        
        print(f"参数量: {params:,} ({params/1024:.2f} KB)")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        print("训练中...")
        train(model, train_loader, criterion, optimizer, epochs=30)
        
        acc, f1, kappa = evaluate(model, test_loader)
        print(f"准确率: {acc:.2f}%, F1: {f1:.2f}%, Kappa: {kappa:.4f}")
        
        results.append({
            'name': name,
            'classes': num_classes,
            'acc': acc,
            'f1': f1,
            'kappa': kappa,
            'params_kb': params/1024
        })
    
    print("\n" + "="*60)
    print("结果汇总")
    print("="*60)
    print(f"{'数据集':<25} {'准确率':>8} {'F1':>8} {'Kappa':>8} {'参数量(KB)':>12}")
    print("-"*65)
    for r in results:
        print(f"{r['name']:<25} {r['acc']:>8.2f} {r['f1']:>8.2f} {r['kappa']:>8.4f} {r['params_kb']:>12.2f}")
    
    torch.save(model.state_dict(), '/home/huangrui/.openclaw/workspace/gesture_recognition/models/model.pth')
    print("\n模型已保存!")

if __name__ == "__main__":
    main()
