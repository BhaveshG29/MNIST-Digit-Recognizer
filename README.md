# MNIST Digit Recognition - Artificial Neural Network

A from-scratch implementation of a 2-layer artificial neural network for handwritten digit classification on the MNIST dataset. This project demonstrates fundamental deep learning concepts including forward propagation, backpropagation, and gradient descent optimization.

## Overview

This neural network classifier achieves digit recognition by implementing a fully connected architecture with:
- **Input Layer**: 784 neurons (28×28 pixel flattened images)
- **Hidden Layer**: 128 neurons with ReLU activation
- **Output Layer**: 10 neurons with softmax activation (one for each digit 0-9)

## Features

- **Pure NumPy Implementation**: No high-level frameworks; all neural network operations built from first principles
- **Complete Training Pipeline**: Data loading, preprocessing, training with configurable hyperparameters
- **Inference & Visualization**: Interactive testing on MNIST test set with digit visualization
- **Model Persistence**: Pre-trained weights saved and loaded via NumPy's `.npz` format
- **Training Monitoring**: Epoch-wise accuracy tracking with progress updates

## Project Structure

```
└codes/
   ├── ANN_lib.py          # Neural network class with all core functionality
   ├── main.py             # Interactive inference and testing interface
└── data/
    ├── train.parquet   # Training dataset (MNIST)
    ├── test.parquet    # Testing dataset (MNIST)
    └── Precompiled.npz # Pre-trained model weights
```

## Installation

Ensure you have Python 3.7+ with required dependencies:

```bash
pip install numpy pandas pillow matplotlib
```

## Usage

### Training the Model

Run the neural network training (note: may take several minutes):

```bash
python ANN_lib.py
```

This will:
- Load and preprocess MNIST training data
- Train for 50 epochs with learning rate α = 0.1
- Save trained parameters to `../data/Precompiled.npz`
- Display accuracy every 5 epochs

### Testing & Inference

Run the interactive testing interface:

```bash
python main.py
```

Options:
1. Use pre-trained weights or retrain the model
2. Test on MNIST test dataset (10,000 images)
3. Enter an image index (0-9999) to visualize predictions vs. actual labels

**Example Interaction**:
```
Enter YES if you want you use precompiled data: No

Training...

Epoch:  5 | Accuracy: 35.93%
Epoch: 10 | Accuracy: 60.57%
Epoch: 15 | Accuracy: 69.84%
Epoch: 20 | Accuracy: 74.55%
Epoch: 25 | Accuracy: 77.50%
Epoch: 30 | Accuracy: 79.66%
Epoch: 35 | Accuracy: 81.14%
Epoch: 40 | Accuracy: 82.25%
Epoch: 45 | Accuracy: 83.18%
Epoch: 50 | Accuracy: 84.94%

Final Training Accuracy: 84.94%
Time Taken to Train: 4.2 minutes

==================================================

Enter Yes to use MNIST Test Dataset: y

Testing Accuracy: 86.96%

Enter Image Index Between 0-9999: 45
Actual Digit is 5
Predicted Digit is 5

Enter Image Index Between 0-9999: 24
Actual Digit is 4
Predicted Digit is 4
```

## Model Architecture & Mathematics

### Forward Propagation

**Layer 1** (ReLU hidden layer):
```
Z₁ = W₁ · A₀ + b₁
A₁ = ReLU(Z₁)
```

**Layer 2** (Softmax output layer):
```
Z₂ = W₂ · A₁ + b₂
A₂ = Softmax(Z₂)
```

### Backpropagation

Gradient computation for weight updates:
- Output layer error: δ₂ = A₂ - Y (cross-entropy derivative)
- Hidden layer error: δ₁ = (W₂ᵀ · δ₂) ⊙ ReLU'(Z₁)
- Weight gradients: dW = (1/N) · δ · Aᵀ
- Bias gradients: db = (1/N) · Σ δ

Weights updated via gradient descent: W ← W - α · dW

## Configuration

Modify hyperparameters in `ANN_lib.py` (model method):

| Parameter | Current Value | Description |
|-----------|---------------|-------------|
| Epochs | 50 | Number of training iterations |
| Learning Rate (α) | 0.1 | Gradient descent step size |
| Hidden Layer Size (p) | 128 | Number of neurons in hidden layer |

## Performance

- **Training Accuracy**: 83-85% after 50 epochs
- **Testing Accuracy**: 84-86% on MNIST test set
- **Training Time**: ~3-4 minutes (depends on hardware)

### Sample Run Output

The model demonstrates steady convergence over epochs as shown in actual execution:

```
Training...

Epoch:  5 | Accuracy: 35.93%
Epoch: 10 | Accuracy: 60.57%
Epoch: 15 | Accuracy: 69.84%
Epoch: 20 | Accuracy: 74.55%
Epoch: 25 | Accuracy: 77.50%
Epoch: 30 | Accuracy: 79.66%
Epoch: 35 | Accuracy: 81.14%
Epoch: 40 | Accuracy: 82.25%
Epoch: 45 | Accuracy: 83.18%
Epoch: 50 | Accuracy: 84.94%

Final Training Accuracy: 84.94%
Time Taken to Train: 4.2 minutes

==================================================

Testing Accuracy: 86.96%

Enter Image Index Between 0-9999:45
Actual Digit is 5
Predicted Digit is 5

Enter Image Index Between 0-9999:24
Actual Digit is 4
Predicted Digit is 4
```

This output shows the model achieving steady accuracy improvements throughout training, with final test accuracy around 85%, validating the neural network's digit classification capability.

## Key Implementation Details

- **Image Preprocessing**: Grayscale conversion and normalization (divide by 255)
- **One-Hot Encoding**: Labels converted to categorical format (shape: 10 × N)
- **Weight Initialization**: He initialization for better convergence (√(1/n) scaling)
- **Activation Functions**: ReLU for hidden layer, softmax for output
- **Loss Function**: Cross-entropy (implicit in softmax gradient)

## Educational Value

This project demonstrates:
- Manual implementation of neural network components
- Linear algebra operations with broadcasting in NumPy
- Gradient computation via backpropagation
- Optimization using stochastic gradient descent
- Data preprocessing and normalization techniques
- Model evaluation and performance metrics

## Requirements

- Python 3.7+
- NumPy (matrix operations)
- Pandas (data loading from parquet)
- Pillow (image processing)
- Matplotlib (visualization)

## Author Notes

This implementation prioritizes clarity over optimization.  The project serves as a foundational understanding of how neural networks operate at a mathematical level.

## Contact
- GitHub: [BhaveshG29](https://github.com/BhaveshG29)
- LinkedIn: [Bhavesh Gaikwad](https://www.linkedin.com/in/bhavesh-gaikwad-663a34257/)
