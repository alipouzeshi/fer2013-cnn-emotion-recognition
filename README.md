# Lightweight CNN for Facial Expression Recognition on FER2013

## Dataset

The **FER2013** (Facial Expression Recognition 2013) dataset consists of **35,887 grayscale images** of faces, each resized to **48×48 pixels**. The images are labeled with one of seven emotion categories:

- Angry  
- Disgust  
- Fear  
- Happy  
- Sad  
- Surprise  
- Neutral  

The dataset is split into **28,709 training** and **7,178 test** images. It is widely used as a benchmark for real‑world facial expression recognition due to its challenging variations in lighting, pose, and occlusions.

## State‑of‑the‑Art Performance

Heavy deep learning models (e.g., VGG, ResNet, ensembles) achieve **70–75%** test accuracy on FER2013. For example:

- **VGG‑based models** ≈ 71–73%  
- **ResNet‑50** ≈ 72%  
- **Ensemble methods** can reach up to ~75%  

However, such models have millions of parameters and require significant computational resources, making them unsuitable for mobile or edge deployment.

## Our Goal

Build a **lightweight CNN** that:

- Has **fewer than 700k parameters**  
- Runs quickly on CPU  
- Achieves **competitive accuracy** (target >60%) on the test set  

We deliberately avoid heavy architectures and transfer learning to demonstrate that a simple, custom CNN can still perform reasonably well on this challenging task.

## Approach & Steps

We followed a systematic pipeline:

### 1. Data Preparation
- Images converted to grayscale (1 channel) and normalized to `[-1, 1]`
- **Training augmentations**: random rotation (±10°), horizontal flip
- **Test**: only resizing and normalization

### 2. Flexible CNN Architecture
A modular CNN where the number of convolutional layers, filters, and dropout rate can be varied:

3. Hyperparameter Search
We performed a grid search over:

Learning rates: 0.001, 0.0005

Dropout rates: 0.3, 0.5

Conv configurations: [32,64] (2 layers) and [32,64,128] (3 layers)

Each configuration trained for 20 epochs with early stopping and ReduceLROnPlateau.

Best configuration found:

Learning rate = 0.0005

Dropout = 0.3

Conv channels = [32, 64, 128]

4. Final Training
The best hyperparameters were used to train the model on the full training set (28,709 images) for 50 epochs with early stopping (patience=10). The best model was saved based on validation accuracy.

5. Evaluation
The final model achieved:

Test accuracy: 62.82%

Per‑class performance (best/worst):

Happy: 84.4%

Disgust: 18.0% (small class, challenging expression)

The confusion matrix and classification report show that the model generalizes reasonably well given its size.
