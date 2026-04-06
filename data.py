import os
import cv2
import torch
from torch.utils.data import Dataset

# =============================
# BASE PATHS
# =============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FOLDER = os.path.join(BASE_DIR, "data")
VIDEO_FOLDER = os.path.join(DATA_FOLDER, "video")
IMAGE_FOLDER = os.path.join(DATA_FOLDER, "image")
MODEL_FOLDER = os.path.join(BASE_DIR, "model")

os.makedirs(MODEL_FOLDER, exist_ok=True)


# =============================
# DEVICE
# =============================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)


# =============================
# VIDEO PARAMETERS
# =============================

FPS = 30
IMG_SIZE = 512
CHANNELS = 3

GEN_SECONDS = 30
# =============================
# TRAINING PARAMETERS
# =============================

BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 2e-4
NUM_WORKERS = 4


# =============================
# MODEL PARAMETERS
# =============================

ENCODER_CHANNELS = [64,128,256]

LSTM_INPUT = 256 * 16 * 16
LSTM_HIDDEN = 256 * 16 * 16
LSTM_LAYERS = 1


# =============================
# OUTPUT
# =============================

MODEL_PATH = os.path.join(MODEL_FOLDER,"model/model1.pth")
GENERATED_VIDEO = os.path.join(BASE_DIR,"generated.mp4")


# =========================================================
# DATASET (Loads ALL videos from VIDEO_FOLDER)
# =========================================================

class VideoFrameDataset(Dataset):

    def __init__(self, video_folder, img_size):

        self.img_size = img_size
        self.frame_pairs = []

        videos = os.listdir(video_folder)

        print("Videos found:", videos)

        for video in videos:

            path = os.path.join(video_folder, video)

            cap = cv2.VideoCapture(path)

            frames = []

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                frame = cv2.resize(frame,(img_size,img_size))
                frame = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                frame = frame / 255.0

                frames.append(frame)

            cap.release()

            print(f"{video} frames:", len(frames))

            # create frame pairs
            for i in range(len(frames)-1):

                self.frame_pairs.append(
                    (frames[i],frames[i+1])
                )

        print("Total training pairs:",len(self.frame_pairs))


    def __len__(self):
        return len(self.frame_pairs)


    def __getitem__(self,idx):

        f1,f2 = self.frame_pairs[idx]

        f1 = torch.tensor(f1).permute(2,0,1).float()
        f2 = torch.tensor(f2).permute(2,0,1).float()

        return f1,f2
