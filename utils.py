import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import confusion_matrix
import cv2
from PIL import Image

def load_and_preprocess_data():
    """
    Load MNIST dataset, normalize pixel values, and reshape for CNN.
    """
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Normalize pixel values to be between 0 and 1
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # Reshape to (batch_size, height, width, channels) for CNN
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    # One-hot encode labels
    y_train_cat = to_categorical(y_train, 10)
    y_test_cat = to_categorical(y_test, 10)

    return (x_train, y_train, y_train_cat), (x_test, y_test, y_test_cat)

def plot_training_history(history):
    """
    Plot training & validation accuracy and loss.
    """
    plt.figure(figsize=(12, 4))

    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig('images/training_history.png')
    # plt.show()

def plot_confusion_matrix_sns(y_true, y_pred):
    """
    Plot confusion matrix using Seaborn.
    """
    cm = confusion_matrix(y_true, np.argmax(y_pred, axis=1))
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.savefig('images/confusion_matrix.png')
    # plt.show()

def preprocess_custom_image(image_path):
    """
    Preprocess a custom image (grayscale, resize to 28x28, normalize).
    """
    # Load image using OpenCV
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        raise ValueError(f"Could not load image at {image_path}")

    # Invert colors if necessary (MNIST is white digit on black background)
    # Most user handwriting is black ink on white paper
    # Check if the image is mostly white (mean > 127)
    if np.mean(img) > 127:
        img = cv2.bitwise_not(img)

    # Resize to 28x28
    img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)

    # Normalize
    img = img.astype('float32') / 255.0

    # Reshape for model input (1, 28, 28, 1)
    img = img.reshape(1, 28, 28, 1)

    return img
