# Handwritten Digit Recognition System

A complete machine learning project that uses a Convolutional Neural Network (CNN) to recognize handwritten digits from the MNIST dataset. This project includes a training pipeline, a prediction script for custom images, and an interactive Streamlit GUI.

## 🚀 Features
- **CNN Model**: Achieves ~99% accuracy on the MNIST dataset.
- **Interactive GUI**: Draw digits directly and get real-time predictions.
- **Custom Prediction**: Test the model with your own JPG/PNG images.
- **Visual Analytics**: View training history (accuracy/loss) and confusion matrix.
- **Preprocessing Pipeline**: Automatic grayscaling, resizing, and normalization.

## 📁 Project Structure
```text
handwritten-digit-recognition/
├── data/               # MNIST dataset storage
├── model/              # Saved trained model (.h5)
├── images/             # Visualizations and sample images
├── train.py           # Training script
├── predict.py         # Prediction script for custom images
├── gui.py             # Streamlit graphical interface
├── utils.py           # Preprocessing and plotting utilities
├── requirements.txt   # Project dependencies
└── README.md          # Documentation
```

## 🛠️ Installation

1. **Clone or Download** this project.
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃 Instructions to Run

### 1. Train the Model
Run the following command to download the MNIST dataset and train the CNN:
```bash
python train.py
```
This will save the model to `model/digit_recognizer.h5` and generate performance graphs in the `images/` folder.

### 2. Run the Interactive GUI
Launch the Streamlit app to draw digits or upload your own images:
```bash
streamlit run gui.py
```

### 3. Predict from CLI
You can also predict a single image from the command line:
```bash
python predict.py --image path/to/your_image.png
```

## 📊 Model Performance
- **Training Accuracy**: ~99%+
- **Validation Accuracy**: ~99%
- **Loss**: Categorical Crossentropy

Check `images/training_history.png` and `images/confusion_matrix.png` after training for visual insights.

## 🌍 Real-World Applications
- **Automated Mail Sorting**: Reading ZIP codes on envelopes.
- **Bank Check Processing**: Reading amounts and account numbers.
- **Digitizing Handwritten Documents**: Transforming paper-based records into digital data.
- **Form Processing**: Extracting numerical data from filled forms.

## 🎓 Viva/Portfolio Highlights
- **Architecture**: Explained Conv2D, MaxPooling, Dropout, and Dense layers.
- **Regularization**: Use of Dropout to prevent overfitting.
- **Activation**: ReLU for hidden layers and Softmax for the output layer.
- **Metrics**: Using Accuracy and Confusion Matrix for evaluation.
