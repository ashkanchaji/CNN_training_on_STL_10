# CNN Training on STL-10

A deep learning project implementing Multi-Layer Perceptron (MLP) and Convolutional Neural Network (CNN) architectures for image classification on the STL-10 dataset. This project includes both PyTorch implementations and a custom implementation using a self-built deep learning framework called `mytorch`.

## Overview

This project demonstrates:
1. Custom deep learning framework implementation (mytorch)
2. MLP training on STL-10 dataset
3. CNN training using PyTorch with advanced techniques
4. CNN training using the custom mytorch framework

## Dataset

**STL-10** is a labeled dataset for image recognition containing:
- 10 classes: airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck
- Training set: 5,000 images (500 per class)
- Test set: 8,000 images (800 per class)
- Image size: 96x96 pixels (3 channels)

## Project Structure

```
CNN_training_on_STL_10/
├── PRJ2_1.ipynb           # MLP implementation with PyTorch
├── PRJ2_2.ipynb           # CNN implementation with PyTorch
├── PRJ2_3.ipynb           # CNN implementation with custom mytorch
└── mytorch/               # Custom PyTorch-like deep learning library
    ├── tensor.py          # Tensor class with automatic differentiation
    ├── model.py           # Base model class
    ├── activation/        # Activation functions (ReLU, Sigmoid, Tanh, etc.)
    ├── layer/             # Neural network layers (Conv2d, Linear, MaxPool2d, etc.)
    ├── loss/              # Loss functions (MSE, Cross-Entropy)
    ├── optimizer/         # Optimizers (SGD, Adam, RMSprop, Momentum)
    └── util/              # Utility functions (DataLoader, Flatten, Initializers)
```

## MyTorch Library

A custom implementation of a PyTorch-like deep learning framework built from scratch, featuring:

### Core Components
- **Tensor**: Automatic differentiation engine with computational graph tracking
- **Model**: Base class for neural network models

### Layers
- Linear (Fully Connected)
- Conv2d (2D Convolution)
- MaxPool2d
- AvgPool2d

### Activation Functions
- ReLU
- Leaky ReLU
- Sigmoid
- Tanh
- Softmax
- Step

### Loss Functions
- Mean Squared Error (MSE)
- Cross-Entropy

### Optimizers
- Stochastic Gradient Descent (SGD)
- Momentum
- Adam
- RMSprop

### Utilities
- Custom DataLoader
- Flatten operation
- Weight initializers (Xavier, He)

## Models

### 1. Multi-Layer Perceptron (PRJ2_1.ipynb)

**Architecture:**
- Input: 27,648 features (96x96x3 flattened)
- 4 fully connected layers: 27,648 -> 512 -> 512 -> 256 -> 10
- Batch normalization after each hidden layer
- Dropout (0.4, 0.4, 0.3)
- ReLU activation

**Training Configuration:**
- Optimizer: Adam (lr=0.0008, weight_decay=1e-4)
- Loss: Cross-Entropy
- Epochs: 30
- Batch size: 64
- Learning rate scheduler: ReduceLROnPlateau

**Results:**
- Test Accuracy: 45.00%
- Train Accuracy: 85.74%

### 2. Convolutional Neural Network - PyTorch (PRJ2_2.ipynb)

**Architecture:**
- 3 convolutional blocks (each with 2 conv layers + batch norm + pooling + dropout)
  - Block 1: 3 -> 64 -> 64 channels
  - Block 2: 64 -> 128 -> 128 channels
  - Block 3: 128 -> 256 -> 256 channels
- 2 fully connected layers: 36,864 -> 512 -> 10
- Batch normalization throughout
- Dropout2d (0.25, 0.25, 0.3) and Dropout (0.5)

**Training Configuration:**
- Optimizer: Adam (lr=0.001, weight_decay=1e-4)
- Loss: Cross-Entropy
- Epochs: 50
- Batch size: 64
- Learning rate scheduler: ReduceLROnPlateau
- Data augmentation: Random horizontal flip, random crop, color jitter

**Results:**
- Test Accuracy: 76.04%
- Train Accuracy: 82.48%

### 3. Convolutional Neural Network - MyTorch (PRJ2_3.ipynb)

**Architecture:**
- 3 convolutional blocks:
  - Conv1: 3 -> 32 (3x3) + ReLU + MaxPool
  - Conv2: 32 -> 64 (3x3) + ReLU + MaxPool
  - Conv3: 64 -> 128 (3x3) + ReLU + MaxPool
- 2 fully connected layers: 2,048 -> 512 -> 10
- Xavier/He weight initialization

**Training Configuration:**
- Optimizer: SGD (initial lr=0.012)
- Loss: Cross-Entropy with label smoothing (0.1)
- Epochs: 95
- Batch size: 64
- Learning rate decay: 0.5x at epochs 30, 60, 80
- Weight decay: 5e-4
- Image resizing: 96x96 -> 32x32
- Data augmentation: Random horizontal flip, random crop, Mixup (alpha=0.2)

**Results:**
- Test Accuracy: 60.05%
- Train Accuracy: 67.80%

## Performance Summary

| Model | Framework | Test Accuracy | Train Accuracy | Parameters |
|-------|-----------|---------------|----------------|------------|
| MLP | PyTorch | 45.00% | 85.74% | ~16M |
| CNN | PyTorch | 76.04% | 82.48% | ~2.4M |
| CNN | MyTorch | 60.05% | 67.80% | ~1.5M |

## Key Techniques

### Data Augmentation
- Random horizontal flipping
- Random cropping with padding
- Color jittering (brightness, contrast, saturation)
- Mixup augmentation (custom mytorch implementation)

### Regularization
- Batch normalization
- Dropout and Dropout2d
- Weight decay (L2 regularization)
- Label smoothing

### Optimization
- Adam optimizer (adaptive learning rates)
- SGD with momentum
- Learning rate scheduling (ReduceLROnPlateau and step decay)

## Requirements

```
torch
torchvision
numpy
matplotlib
pillow
```

## Usage

### Running MLP Training
```bash
jupyter notebook PRJ2_1.ipynb
```

### Running CNN with PyTorch
```bash
jupyter notebook PRJ2_2.ipynb
```

### Running CNN with MyTorch
```bash
jupyter notebook PRJ2_3.ipynb
```

Note: STL-10 dataset will be automatically downloaded on first run.

## Implementation Highlights

1. **Custom Autograd Engine**: The mytorch library implements automatic differentiation from scratch, enabling backpropagation through computational graphs.

2. **Convolutional Layers**: Full implementation of forward and backward passes for Conv2d and MaxPool2d operations.

3. **Advanced Training**: Implementation of mixup augmentation, label smoothing, and custom cross-entropy loss for improved generalization.

4. **Modular Design**: Clean separation of concerns with distinct modules for layers, activations, optimizers, and utilities.

## License

This project is part of a Computational Intelligence course assignment.

## Acknowledgments

- STL-10 dataset from Stanford University
- PyTorch framework for reference implementations
