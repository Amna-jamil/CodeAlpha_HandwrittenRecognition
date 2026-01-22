import os
import argparse
import numpy as np
import tensorflow as tf
from utils import preprocess_custom_image
import matplotlib.pyplot as plt

def predict_digit(image_path, model_path='model/digit_recognizer.h5'):
    """
    Load model and predict the digit in the given image.
    """
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}. Please run train.py first.")
        return

    # Load the trained model
    model = tf.keras.models.load_model(model_path)
    
    # Preprocess the custom image
    processed_img = preprocess_custom_image(image_path)
    
    # Make prediction
    prediction = model.predict(processed_img)
    predicted_digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    
    print(f"\nPrediction Results for {os.path.basename(image_path)}:")
    print(f"Predicted Digit: {predicted_digit}")
    print(f"Confidence: {confidence:.2f}%")
    
    # Visualize the prediction
    plt.imshow(processed_img.reshape(28, 28), cmap='gray')
    plt.title(f"Predicted: {predicted_digit} ({confidence:.2f}%)")
    plt.axis('off')
    plt.savefig('images/last_prediction.png')
    # plt.show()
    
    return predicted_digit, confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict handwritten digit from an image.')
    parser.add_argument('--image', type=str, help='Path to the image file', required=True)
    parser.add_argument('--model', type=str, default='model/digit_recognizer.h5', help='Path to the trained model')
    
    args = parser.parse_args()
    predict_digit(args.image, args.model)
