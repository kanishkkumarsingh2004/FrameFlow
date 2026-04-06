import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model import Model
from data import *
from data import VideoFrameDataset


# =========================
# DATASET
# =========================

dataset = VideoFrameDataset(VIDEO_FOLDER, IMG_SIZE)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS
)


# =========================
# MODEL
# =========================

model = Model().to(DEVICE)


# =========================
# LOAD MODEL IF EXISTS
# =========================

if os.path.exists(MODEL_PATH):
    print("Loading existing model...")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    print("Model loaded successfully")
else:
    print("No existing model found. Training from scratch.")


# =========================
# LOSS + OPTIMIZER
# =========================

criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================
# TRAINING LOOP
# =========================

for epoch in range(EPOCHS):

    total_loss = 0

    for frame, next_frame in loader:

        frame = frame.to(DEVICE)
        next_frame = next_frame.to(DEVICE)

        pred = model(frame)

        loss = criterion(pred, next_frame)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS} Loss: {total_loss/len(loader)}")


# =========================
# SAVE MODEL
# =========================

torch.save(model.state_dict(), MODEL_PATH)

print("Model saved to:", MODEL_PATH)