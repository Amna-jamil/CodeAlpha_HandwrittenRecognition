import os
import tensorflow as tf
from tensorflow.keras import layers, models
from utils import load_and_preprocess_data, plot_training_history, plot_confusion_matrix_sns

def create_model():
    """
    Define a Convolutional Neural Network (CNN) architecture.
    """
    model = models.Sequential([
        # First Convolutional block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        
        # Second Convolutional block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Third Convolutional block
        layers.Conv2D(64, (3, 3), activation='relu'),
        
        # Flatten and Dense layers
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5), # Regularization to prevent overfitting
        layers.Dense(10, activation='softmax') # Output layer for 10 classes
    ])
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

def main():
    # 1. Load Data
    (x_train, y_train, y_train_cat), (x_test, y_test, y_test_cat) = load_and_preprocess_data()
    
    # 2. Create Model
    model = create_model()
    model.summary()
    
    # 3. Train Model
    print("\nStarting training...")
    epochs = 10 
    batch_size = 64
    
    history = model.fit(
        x_train, y_train_cat,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2, # Use 20% of training data for validation
        verbose=1
    )
    
    # 4. Evaluate Model
    print("\nEvaluating model on test data...")
    test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"Test Accuracy: {test_acc:.4f}")
    
    # 5. Visualize Results
    if not os.path.exists('images'):
        os.makedirs('images')
        
    print("Generating training graphs...")
    plot_training_history(history)
    
    print("Generating confusion matrix...")
    y_pred = model.predict(x_test)
    plot_confusion_matrix_sns(y_test, y_pred)
    
    # 6. Save Model
    if not os.path.exists('model'):
        os.makedirs('model')
        
    model_path = os.path.join('model', 'digit_recognizer.h5')
    model.save(model_path)
    print(f"\nModel saved to {model_path}")

if __name__ == "__main__":
    main()
