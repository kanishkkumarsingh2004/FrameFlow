# FrameFlow

Predict and generate video frames using deep learning. An Encoder-LSTM-Decoder architecture that learns temporal dynamics between frames for auto-regressive video synthesis.

## Overview

FrameFlow is a deep learning project designed to predict and generate video frames. The system learns the temporal relationships between consecutive frames and uses this knowledge to synthesize new video content through auto-regressive generation.

### Key Features

- **Frame Prediction**: Predict the next frame given an input frame
- **Auto-regressive Generation**: Generate multiple frames by feeding predictions back as input
- **CNN Feature Extraction**: Extract spatial features using convolutional neural networks
- **Temporal Modeling**: Capture motion dynamics using LSTM networks
- **High Resolution Output**: Generate 512x512 RGB frames at 30 FPS

## Approach & Logic

### Training Approach

1. **Input**: Single frame (t) - a 512x512 RGB image
2. **Target**: Next frame (t+1) - the subsequent frame in the video
3. **Loss**: MSE (Mean Squared Error) between predicted and actual frame
4. **Optimization**: Adam optimizer with learning rate 2e-4

The model learns to predict frame(t+1) given frame(t) by minimizing pixel-wise difference.

### Generation Approach

1. Start with an initial frame (seed frame)
2. Predict the next frame using trained model
3. Feed predicted frame back as input for next prediction
4. Repeat for desired number of frames (default: 900 frames = 30 seconds)

This autoregressive process allows generating arbitrary-length videos from a single seed frame.

### Mathematical Approach

The frame prediction can be expressed as a mathematical function:

**Frame Prediction Function:**
```
F(a) = b
```

Where:
- `a` = Input frame at time `t` (512×512×3 RGB image)
- `b` = Generated frame at time `t+1` (512×512×3 RGB image)
- `F` = Neural network function (Encoder → LSTM → Decoder)

**Full Form:**
```
b = f(a) = D(LSTM(E(a)))
```

Where:
- `E(a)` = Encoder function extracting spatial features from frame `a`
- `LSTM(...)` = Temporal modeling layer capturing motion dynamics
- `D(...)` = Decoder function reconstructing the predicted frame

**Auto-regressive Generation:**
```
a₁ → b₁ → a₂ → b₂ → a₃ → ... → aₙ → bₙ
```

Where each predicted frame `bᵢ` becomes the input `aᵢ₊₁` for the next prediction.

**Loss Function (Training):**
```
L = MSE(b, ŷ) = (1/N) Σᵢ (bᵢ - ŷᵢ)²
```
Where `ŷ` is the ground truth frame at time `t+1`.
Input Frame (512x512x3)
    │
    ▼
┌─────────────────┐
│    Encoder      │  Conv2d(3→32→64→128) + AdaptiveAvgPool2d(4×4)
│  (Spatial FE)   │  Output: 128×4×4 = 2048 features
└─────────────────┘
    │
    ▼
┌─────────────────┐
│     LSTM        │  Input: 2048, Hidden: 512
│ (Temporal FE)   │  Captures temporal dynamics
└─────────────────┘
    │
    ▼
┌─────────────────┐
│   FC Layer      │  Linear(512→2048)
└─────────────────┘
    │
    ▼
┌─────────────────┐
│    Decoder      │  ConvTranspose2d(128→64→32→16→8→4→2→3)
│ (Reconstruction)│  Output: 512×512×3
└─────────────────┘
    │
    ▼
Predicted Frame (512x512x3)
```

### Component Details

#### Encoder (CNN)

```python
self.conv = nn.Sequential(
    nn.Conv2d(3, 32, 4, 2, 1),    # 512→256
    nn.ReLU(),
    nn.Conv2d(32, 64, 4, 2, 1),   # 256→128
    nn.ReLU(),
    nn.Conv2d(64, 128, 4, 2, 1),  # 128→64
    nn.ReLU()
)
self.pool = nn.AdaptiveAvgPool2d((4,4))  # Compress to 4×4
```

Spatial resolution progression: 512 → 256 → 128 → 64 → 4 (via pooling)

#### LSTM Layer

```python
self.temporal = nn.LSTM(
    input_size=2048,    # 128×4×4
    hidden_size=512,
    num_layers=1,
    batch_first=True
)
```

Processes sequential features to learn temporal patterns between frames.

#### Decoder (Transposed CNN)

```python
self.deconv = nn.Sequential(
    nn.ConvTranspose2d(128, 64, 4, 2, 1),  # 4→8
    nn.ConvTranspose2d(64, 32, 4, 2, 1),   # 8→16
    nn.ConvTranspose2d(32, 16, 4, 2, 1),    # 16→32
    nn.ConvTranspose2d(16, 8, 4, 2, 1),     # 32→64
    nn.ConvTranspose2d(8, 4, 4, 2, 1),    # 64→128
    nn.ConvTranspose2d(4, 2, 4, 2, 1),     # 128→256
    nn.ConvTranspose2d(2, 3, 4, 2, 1),     # 256→512
    nn.Sigmoid()                          # Normalize to [0,1]
)
```

Upscales features back to original resolution: 4 → 8 → 16 → 32 → 64 → 128 → 256 → 512

### Key Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Image Size | 512×512 | Input/output frame resolution |
| Channels | 3 | RGB channels |
| Encoder Channels | 32 → 64 → 128 | Convolutional feature progression |
| LSTM Hidden | 512 | Temporal memory dimension |
| LSTM Input | 2048 | Flattened encoder output (128×4×4) |
| Batch Size | 8 | Training batch size |
| Learning Rate | 2e-4 | Adam optimizer learning rate |
| Epochs | 2 | Number of training epochs |
| FPS | 30 | Output video frame rate |
| Generation Seconds | 30 | Video duration to generate |

## Project Structure

```
FrameFlow/
├── data.py              # Dataset, paths, hyperparameters
├── model.py            # Encoder-LSTM-Decoder architecture
├── train.py             # Training script
├── test.py             # Video generation script
├── README.md           # Project documentation
├── model/              # Saved model weights
│   └── model1.pth
├── data/
│   ├── video/         # Input videos for training (.mp4)
│   │   └── *.mp4
│   └── image/        # Initial frame for generation
│       └── frame1.jpg
└── generated.mp4      # Output generated video
```

## Requirements

### Hardware

- **Training**: GPU recommended (CUDA-enabled)
- **Inference**: Can run on CPU (slower)
- **RAM**: Minimum 8GB recommended
- **Storage**: 2GB+ for datasets and outputs

### Software Dependencies

```txt
# requirements.txt
torch>=2.0.0
opencv-python>=4.8.0
numpy>=1.24.0
```

### Python Version

- Python 3.8+
- PyTorch 2.0+

## Installation

### 1. Clone or Navigate to Project

```bash
cd FrameFlow
```

### 2. Create Virtual Environment

```bash
# Linux/Mac
python -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate.bat
# or
venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install torch opencv-python numpy
```

Or with requirements.txt:

```bash
pip install -r requirements.txt
```

### 4. Verify Installation

```python
import torch
import cv2
print(f"PyTorch: {torch.__version__}")
print(f"OpenCV: {cv2.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
```

## Usage

### 1. Prepare Training Data

Place video files in `data/video/` folder:

```
data/video/
├── video1.mp4
├── video2.mp4
└── video3.mp4
```

Supported formats: MP4, AVI, MOV, MKV

The dataset automatically:
- Loads all videos from the folder
- Extracts frames from each video
- Creates consecutive frame pairs (t, t+1)
- Handles resizing to 512×512

### 2. Prepare Seed Image

Place the initial frame for generation:

```
data/image/
└── frame1.jpg
```

Any valid image format (JPG, PNG, etc.) with sufficient resolution.

### 3. Train the Model

```bash
python train.py
```

Expected output:

```
Using device: cuda
Videos found: ['video1.mp4', 'video2.mp4']
video1.mp4 frames: 120
video2.mp4 frames: 180
Total training pairs: 299
No existing model found. Training from scratch.
Epoch 1/2 Loss: 0.0123
Epoch 2/2 Loss: 0.0089
Model saved to: model/model1.pth
```

Training saves checkpoint after each epoch to `model/model1.pth`.

### 4. Generate Video

```bash
python test.py
```

Expected output:

```
------------------------------
VIDEO GENERATION SUMMARY
------------------------------
Generated video saved at: generated.mp4
Duration:        30.00 seconds
Quality:         512x512
Aspect Ratio:    1.00
File Size:       1.24 MB
Total Frames:    900
FPS:             30
------------------------------
```

### 5. View Results

Open `generated.mp4` in any video player (VLC, default player, etc.)

## Configuration

Modify parameters in `data.py`:

### Video Parameters

```python
# Output video settings
FPS = 30                    # Frames per second
IMG_SIZE = 512             # Frame resolution (width & height)
CHANNELS = 3               # RGB channels
GEN_SECONDS = 30            # Video duration in seconds
```

### Training Parameters

```python
BATCH_SIZE = 8             # Training batch size
EPOCHS = 2                 # Number of training epochs
LEARNING_RATE = 2e-4       # Adam learning rate
NUM_WORKERS = 4             # DataLoader workers
```

### Model Parameters

```python
# Architecture (defined in model.py)
ENCODER_CHANNELS = [64, 128, 256]
LSTM_INPUT = 256 * 16 * 16
LSTM_HIDDEN = 256 * 16 * 16
LSTM_LAYERS = 1
```

### Output Paths

```python
# File paths
MODEL_PATH = "model/model1.pth"
GENERATED_VIDEO = "generated.mp4"
```

### Custom Training

To train longer or with different settings:

```python
# In data.py
EPOCHS = 50                # More epochs for better quality
BATCH_SIZE = 16           # Larger batch if GPU memory allows
GEN_SECONDS = 60            # Longer video (requires more VRAM)
```

## Model Loading & Inference

### Load Pre-trained Model

```python
import torch
from model import Model

model = Model()
model.load_state_dict(torch.load("model/model1.pth"))
model.eval()
```

### Single Frame Prediction

```python
import cv2
import torch

# Load and preprocess frame
img = cv2.imread("frame.jpg")
img = cv2.resize(img, (512, 512))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = img / 255.0
frame = torch.tensor(img).permute(2,0,1).unsqueeze(0).float()

# Predict next frame
with torch.no_grad():
    pred = model(frame)
    
# Convert back to image
pred = pred.squeeze().permute(1,2,0).numpy()
pred = (pred * 255).astype(np.uint8)
```

### Batch Inference

```python
# Process multiple frames
frames = [load_frame(i) for i in range(n)]
batch = torch.stack(frames)

with torch.no_grad():
    predictions = model(batch)
```

## Performance Tips

### Training Speed

- Use GPU: Ensure CUDA is available
- Increase BATCH_SIZE if memory allows
- Reduce NUM_WORKERS on low-end systems
- Enable DataLoader pin_memory for GPU training

### Generation Speed

- GPU generation is significantly faster
- Reduce GEN_SECONDS for faster iteration
- Lower IMG_SIZE (must be power of 2 × 2^n)
- Process in batches if generating many frames

### Memory Optimization

```python
# Reduce image size
IMG_SIZE = 256  # Use 256 instead of 512

# Reduce batch size
BATCH_SIZE = 4

# Use gradient checkpointing (saves VRAM)
model.use_checkpoint = True
```

## Troubleshooting

### Common Issues

#### Out of Memory (OOM)

```
RuntimeError: CUDA out of memory
```

Solutions:
- Reduce BATCH_SIZE
- Reduce IMG_SIZE
- Clear GPU cache: `torch.cuda.empty_cache()`
- Close other GPU applications

#### No Videos Found

```
Videos found: []
```

Solutions:
- Check `data/video/` folder exists
- Ensure video files have .mp4 extension
- Verify file is a valid video (not corrupted)

#### Model Not Found

```
No existing model found. Training from scratch.
```

This is normal for first run. After training, model saves to `model/model1.pth`.

#### Import Errors

```
ModuleNotFoundError: No module named 'cv2'
```

Solutions:
- Activate virtual environment
- Reinstall: `pip install opencv-python`

#### Video Not Playing

```
Unable to write video
```

Solutions:
- Install correct codec: `pip install opencv-python`
- Check GENERATED_VIDEO path is valid
- Verify FFmpeg is installed

### Debug Mode

```python
# Add to train.py for debugging
torch.autograd.set_detect_anomaly(True)

# Or enable gradient tracking
for param in model.parameters():
    param.requires_grad = True
```

### Logging

```python
# Add verbose output
print(f"Input shape: {frame.shape}")
print(f"Output shape: {pred.shape}")
print(f"Loss: {loss.item()}")
```

## Technical Deep Dive

### Loss Function

Mean Squared Error (MSE):

```python
criterion = nn.MSELoss()
loss = criterion(predicted_frame, target_frame)
```

Pixel-wise L2 loss penalizes large deviations proportionally to squared error.

### Optimizer

Adam optimizer:

```python
optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE  # 2e-4
)
```

Adam combines:
- Momentum (first-order gradients)
- RMSProp (second-order gradients)
- Adaptive learning rates per parameter

### Learning Rate Schedule

Default: Constant LR of 2e-4

For advanced training, consider:

```python
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 
    mode='min', 
    patience=5,
    factor=0.5
)
```

### Activation Functions

- ReLU after convolutional layers: `nn.ReLU()`
- Sigmoid at output: `nn.Sigmoid()` (normalizes to [0,1])

### Weight Initialization

PyTorch default initialization:
- Conv2d: Kaiming uniform
- Linear: Kaiming uniform
- LSTM: Orthogonal

### Data Preprocessing

1. Resize to 512×512
2. Convert BGR → RGB
3. Normalize to [0,1] (divide by 255)
4. Convert to tensor (C×H×W format)

### Data Augmentation (Optional)

For better generalization:

```python
# Add to __getitem__ in data.py
import random

if random.random() > 0.5:
    frame = cv2.flip(frame, 1)  # Horizontal flip
    
# Brightness/contrast (advanced)
alpha = random.uniform(0.8, 1.2)  # contrast
beta = random.uniform(-0.1, 0.1)    # brightness
frame = frame * alpha + beta
```

## Advanced Topics

### Conditional Generation

To generate specific content:

```python
# Modify Model class
class ConditionalModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.class_embedding = nn.Embedding(num_classes, 512)
        # ... rest of model
    
    def forward(self, x, class_id):
        feat = self.encoder(x)
        emb = self.class_embedding(class_id)
        # combine features
```

### Video Interpolation

Generate intermediate frames:

```python
# Generate 2 intermediate frames
frame1 = input_frame
frame3 = target_frame

# Interpolate
frame2a = model(frame1)      # predict frame2 from frame1
frame2b = model(frame3)      # predict frame2 from frame3

# Average for smooth transition
frame2 = (frame2a + frame2b) / 2
```

### Multi-Scale Generation

Generate at lower resolution, upsample:

```python
# Train at 256, generate at 512
IMG_SIZE = 256  # training
# Then upsample output
upsampled = cv2.resize(generated_frame, (512, 512))
```

### Style Transfer

Apply artistic style:

```python
# Add style label to training
self.style_embedding = nn.Embedding(num_styles, 256)
```

## Examples

### Example 1: Basic Training

```bash
python train.py
```

### Example 2: Custom Generation Duration

```python
# Edit data.py
GEN_SECONDS = 60  # 1 minute video
FPS = 60          # 60 FPS for smoothness

# Then generate
python test.py
```

### Example 3: Multiple Seeds

```python
# Generate from multiple starting frames
seed_frames = ["frame1.jpg", "frame2.jpg", "frame3.jpg"]

for seed in seed_frames:
    initial_frame = load_frame(seed)
    generate_video(initial_frame, f"output_{seed}")
```

## Contributing

Contributions welcome:

1. Fork the repository
2. Create feature branch
3. Add tests
4. Submit pull request

## License

MIT License

## Citation

If you use FrameFlow in your research:

```bibtex
@software{FrameFlow,
  title = {FrameFlow: Video Frame Prediction with Deep Learning},
  author = {Your Name},
  year = {2024}
}
```

## Acknowledgments

- PyTorch team for the deep learning framework
- OpenCV team for video processing tools
- Research papers on video prediction and frame interpolation

## FAQ

### Q: Can I train on CPU?

Yes, but training will be significantly slower. Use GPU for production.

### Q: What video formats are supported?

Any format OpenCV can read: MP4, AVI, MOV, MKV, FLV, etc.

### Q: How many frames per video?

The model generates one frame per prediction. A 30-second video at 30 FPS requires 900 predictions.

### Q: Can I use pretrained weights?

Currently, training from scratch is supported. Pre-trained models coming soon.

### Q: Why does quality degrade over time?

Auto-regressive models accumulate errors. This is called error accumulation. Solutions:
- Use higher quality training data
- Train for more epochs
- Add discriminator for adversarial training