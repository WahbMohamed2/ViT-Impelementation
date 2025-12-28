# Vision Transformer (ViT) for CIFAR-10 Classification

A PyTorch implementation of Vision Transformer for image classification on the CIFAR-10 dataset.

![Airplane Prediction](assets/airplane-prediction.png)

## Overview

This project implements a Vision Transformer (ViT) model from scratch using PyTorch to classify images from the CIFAR-10 dataset. The model achieves competitive accuracy by treating images as sequences of patches and processing them through transformer encoder blocks.

## Model Architecture

### Key Components

1. **Patch Embedding Layer**
   - Converts input images into sequences of fixed-size patches
   - Uses a convolutional layer with kernel size = stride = patch size
   - Adds learnable positional embeddings
   - Prepends a learnable classification token (CLS token)

2. **Transformer Encoder**
   - Multi-head self-attention mechanism
   - Layer normalization
   - MLP blocks with GELU activation
   - Residual connections
   - Dropout for regularization

3. **Classification Head**
   - Uses the CLS token output from the final encoder layer
   - Linear layer mapping to 10 classes (CIFAR-10)

## Hyperparameters

```python
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 3e-4
PATCH_SIZE = 4
IMAGE_SIZE = 32
CHANNELS = 3
EMBED_DIM = 256
NUM_HEADS = 16
DEPTH = 6
MLP_DIM = 512
DROP_RATE = 0.1
```

## Data Augmentation

Training data augmentation includes:
- Random cropping with padding
- Random horizontal flipping
- Color jittering (brightness, contrast, saturation, hue)
- Normalization

## Requirements

```
torch
torchvision
numpy
matplotlib
tqdm
streamlit (for the demo app)
pillow
```

Install dependencies:
```bash
pip install torch torchvision numpy matplotlib tqdm streamlit pillow
```

## Training

The model is trained using:
- **Loss Function**: CrossEntropyLoss
- **Optimizer**: Adam with learning rate 3e-4
- **Device**: CUDA if available, otherwise CPU

## Model Performance

The model's training and test accuracy are tracked across epochs and visualized using matplotlib.

## Usage

### Training the Model

```python
# Run the notebook cells sequentially
# The model will be trained for 30 epochs
# Training progress will be displayed with loss and accuracy metrics
```

### Saving the Model

```python
# Save the trained model
torch.save(model.state_dict(), 'src/vit_cifar10_model.pth')
```

### Loading the Model

```python
model = VisionTransformer(
    IMAGE_SIZE, PATCH_SIZE, CHANNELS, 10, 
    EMBED_DIM, DEPTH, NUM_HEADS, MLP_DIM, DROP_RATE
)
model.load_state_dict(torch.load('src/vit_cifar10_model.pth'))
model.eval()
```

### Running the Demo App

**Option 1: Local Python Environment**
```bash
pip install -r requirements.txt
streamlit run vit_demo_app.py
```

**Option 2: Docker** (Recommended)
```bash
docker-compose up --build
```
Then open http://localhost:8501 in your browser.

### Testing Predictions

Upload an image through the Streamlit interface to:
- Get real-time classification results
- View attention heatmaps showing what the model focuses on
- See confidence scores for all 10 CIFAR-10 classes

![Example Prediction](assets/deer-prediction-details.png)

## Streamlit Demo App

A Streamlit application is provided for interactive testing of the trained model. The app features:
- Image upload functionality
- Real-time prediction
- Attention heatmap visualization
- Confidence scores for all classes

### Demo Screenshots

**Prediction with Attention Heatmap:**

![Deer Prediction](assets/deer-prediction.png)

**Detailed Analysis:**

![Deer Prediction Details](assets/deer-prediction-details.png)

**Additional Predictions:**

<p float="left">
  <img src="assets/truck-prediction.png" width="400" />
  <img src="assets/airplane-prediction.png" width="400" />
</p>

Run the app:
```bash
streamlit run vit_demo_app.py
```

## Model Architecture Details

### Patch Embedding
- Input: (B, 3, 32, 32)
- Output: (B, 65, 256) where 65 = 64 patches + 1 CLS token

### Transformer Encoder
- 6 encoder blocks
- Each block contains:
  - Multi-head attention (16 heads)
  - MLP with hidden dimension 512
  - Layer normalization
  - Dropout (0.1)

### Classification Head
- Input: CLS token embeddings (B, 256)
- Output: Class logits (B, 10)

## CIFAR-10 Classes

0. Airplane
1. Automobile
2. Bird
3. Cat
4. Deer
5. Dog
6. Frog
7. Horse
8. Ship
9. Truck

## Project Structure

```
.
├── Untitled29.ipynb          # Main training notebook
├── vit_demo_app.py            # Streamlit demo application
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Docker container configuration
├── docker-compose.yml         # Docker Compose setup
├── .dockerignore              # Docker ignore file
├── src/
│   └── vit_cifar10_model.pth  # Saved model weights
├── assets/                    # Demo screenshots and images
│   ├── airplane-prediction.png
│   ├── deer-prediction.png
│   ├── deer-prediction-details.png
│   └── truck-prediction.png
└── dataset/                   # CIFAR-10 dataset (auto-downloaded)
```

## References

- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

## License

MIT License

## Author

Vision Transformer implementation for CIFAR-10 classification