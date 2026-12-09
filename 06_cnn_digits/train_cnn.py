"""
Project 6: Train your first convolutional neural network (CNN).

Instead of writing rules for each digit, we show the network 1,437
labelled handwritten digits and let it learn its own filters.
The dataset (8x8 pixel digits) ships with scikit-learn, so no download is needed.

Run:  python 06_cnn_digits/train_cnn.py
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
torch.manual_seed(0)

# 1. Load 1,797 digits (8x8 grey images, values 0-16) and keep 20% aside for the test.
digits = load_digits()
X = digits.images.astype(np.float32) / 16.0
y = digits.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
print(f"Training images: {len(X_train)}, test images: {len(X_test)}")

to_tensor = lambda a: torch.tensor(a).unsqueeze(1)  # add the channel dimension: (N, 1, 8, 8)
Xtr, Xte = to_tensor(X_train), to_tensor(X_test)
ytr, yte = torch.tensor(y_train), torch.tensor(y_test)

# 2. The network: two convolution layers learn edge and stroke filters,
#    pooling shrinks the image, and a final layer picks one of 10 digits.
model = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),   # 16 filters, output 16x8x8
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),  # 32 filters, output 32x8x8
    nn.MaxPool2d(2),                                          # output 32x4x4
    nn.Flatten(),
    nn.Linear(32 * 4 * 4, 64), nn.ReLU(),
    nn.Linear(64, 10),
)
print(f"Parameters to learn: {sum(p.numel() for p in model.parameters()):,}")

loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

# 3. Training loop: predict, measure the error, nudge every weight to reduce it.
for epoch in range(1, 31):
    model.train()
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 64):
        idx = perm[i:i + 64]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()
    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            acc = (model(Xte).argmax(1) == yte).float().mean().item()
        print(f"Epoch {epoch:2d}: loss {loss.item():.3f}, test accuracy {acc:.1%}")

# 4. Which digits did it get wrong?
with torch.no_grad():
    pred = model(Xte).argmax(1).numpy()
wrong = np.where(pred != y_test)[0]
print(f"Mistakes: {len(wrong)} of {len(y_test)}")
for i in wrong[:5]:
    print(f"  true {y_test[i]}, predicted {pred[i]}")
torch.save(model.state_dict(), OUT / "digits_cnn.pt")
print(f"Saved the trained model to {OUT / 'digits_cnn.pt'}")
