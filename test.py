import os
import torch
import cv2
import numpy as np

from model import Model
from data import *


model = Model().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()


img = cv2.imread(f"{IMAGE_FOLDER}/frame1.jpg")

img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = img / 255.0

frame = torch.tensor(img).permute(2,0,1).unsqueeze(0).float().to(DEVICE)

frames = []

total_frames = GEN_SECONDS * FPS


with torch.no_grad():

    for i in range(total_frames):

        next_frame = model(frame)

        frame = next_frame

        out = next_frame.squeeze().permute(1,2,0).cpu().numpy()
        out = (out * 255).astype(np.uint8)

        frames.append(out)


h,w,_ = frames[0].shape

video = cv2.VideoWriter(
    GENERATED_VIDEO,
    cv2.VideoWriter_fourcc(*"mp4v"),
    FPS,
    (w,h)
)

for f in frames:
    video.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))

video.release()

# Calculate Metadata
duration = total_frames / FPS
file_size_mb = os.path.getsize(GENERATED_VIDEO) / (1024 * 1024)
aspect_ratio = w / h

print("-" * 30)
print("VIDEO GENERATION SUMMARY")
print("-" * 30)
print(f"Generated video saved at: {GENERATED_VIDEO}")
print(f"Duration:        {duration:.2f} seconds")
print(f"Quality:         {w}x{h}")
print(f"Aspect Ratio:    {aspect_ratio:.2f}")
print(f"File Size:       {file_size_mb:.2f} MB")
print(f"Total Frames:    {total_frames}")
print(f"FPS:             {FPS}")
print("-" * 30)