import os, cv2, mediapipe as mp, numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

print('ASL 训练 (排除 NOTHING)')

root = 'datasets/asl_alphabet_train/asl_alphabet_train'
classes = sorted([d for d in os.listdir(root) if d != 'nothing'])
print(f'类别: {len(classes)}')

extractor = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

X, y = [], []
for ci, cn in enumerate(classes):
    imgs = sorted([f for f in os.listdir(os.path.join(root, cn)) if f.endswith('.jpg')])[:300]
    cnt = 0
    for im in imgs:
        img = cv2.imread(os.path.join(root, cn, im))
        if img is None:
            continue
        img = cv2.resize(img, (224, 224))
        res = extractor.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if res.multi_hand_landmarks:
            kp = []
            for lm in res.multi_hand_landmarks[0].landmark:
                kp.extend([lm.x, lm.y, lm.z])
            X.append(kp)
            y.append(ci)
            cnt += 1
    if ci % 5 == 0:
        print(f'{cn}: {cnt}')

extractor.close()
X, y = np.array(X, dtype=np.float32), np.array(y)
print(f'样本: {len(X)}')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f'训练: {len(X_train)}, 测试: {len(X_test)}')

class M(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.c = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU()
        )
        self.f = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, n))
    
    def forward(self, x):
        return self.f(self.c(x.view(x.size(0), 1, 7, 9)).mean(-1).mean(-1))

m = M(len(classes))
o = torch.optim.Adam(m.parameters(), lr=0.001)
c = nn.CrossEntropyLoss()

for e in range(30):
    m.train()
    for bx, by in DataLoader(list(zip(X_train, y_train)), batch_size=64, shuffle=True):
        bx = torch.FloatTensor(bx)
        by = torch.LongTensor(by)
        o.zero_grad()
        c(m(bx), by).backward()
        o.step()
    if (e+1) % 10 == 0:
        m.eval()
        preds = m(torch.FloatTensor(X_test)).argmax(1).numpy()
        print(f'Epoch {e+1}: {100*accuracy_score(y_test, preds):.2f}%')

m.eval()
preds = m(torch.FloatTensor(X_test)).argmax(1).numpy()
acc = 100 * accuracy_score(y_test, preds)
print(f'准确率: {acc:.2f}%')
torch.save({'model': m.state_dict(), 'classes': classes, 'accuracy': acc}, 'models/ASL_Alphabet_paper_model.pth')
print('已保存')
