import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

import kagglehub
import os
import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix


def load_data():
    imgs = []
    labels = []

    path = kagglehub.dataset_download("bhavikjikadara/dog-and-cat-classification-dataset")
    cat_dir = os.path.join(path, "PetImages", "Cat")
    dog_dir = os.path.join(path, "PetImages", "Dog")


    IMG_SIZE = 128  # constant size for CNN
    IMG_EXTENSIONS = (".jpg", ".jpeg", ".png")

    #check if image is readable if it is resize to IMG_SIZE and add it to the imgs array.
    for file in os.listdir(cat_dir):
        if file.lower().endswith(IMG_EXTENSIONS):
            img_path = os.path.join(cat_dir, file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                imgs.append(img)
                labels.append(0)          

    for file in os.listdir(dog_dir):
        if file.lower().endswith(IMG_EXTENSIONS):
            img_path = os.path.join(dog_dir, file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                imgs.append(img)
                labels.append(1)          
    return imgs, labels

def prepare_features(imgs, labels):
    # Convert to numpy arrays and normalize
    X = np.array(imgs) / 255.0
    y = np.array(labels)
    return X, y
    

def prepare_CNN_model():
    IMG_SIZE = 128  
    model = Sequential([
        # First Block
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Second Block
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Third Block
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Fully xonnected layers
        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(1, activation='sigmoid')  # this is a binarry classification so we will use sigmoid as activation func and make dense 1
    ])
    print(model.summary())
    return model



def train_model( model, X_train, y_train):

    model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
    )

    # Early stop callback
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=1
    )
    visual(visualfor="train", history=history)
    return model


def visual(visualfor, history=None, cm=None):
    if visualfor == "train":
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        # plots taken from web 
        # Accuracy plot
        axes[0].plot(history.history['accuracy'], label='Train Accuracy')
        axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)

        # Loss plot
        axes[1].plot(history.history['loss'], label='Train Loss')
        axes[1].plot(history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.show()
    elif visualfor == "test" and cm is not None:
        # Confusion matrix visual
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Cat', 'Dog'], yticklabels=['Cat', 'Dog'])
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()
    else:
        return

def main():
    print("loading the data...")
    imgs, labels = load_data()
    print("*" *40)

    print("preparing the data...")
    X, y = prepare_features(imgs=imgs,labels=labels)
    # Split data to test and train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print("*" *40)

    print("preparing the model...")
    model = prepare_CNN_model()
    print("*" *40)

    print("training the model....")
    train_model(model=model, X_train=X_train, y_train=y_train)
    print("*" *40)

    print("testing the model...")    
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")    
    # Predictions
    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    # Classification Report
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))
    cm = confusion_matrix(y_test, y_pred)
    visual(visualfor="test", cm=cm)

    # Save the model        
    model.save('cats_dogs_cnn_model.h5')
    print("Model saved as 'cats_dogs_cnn_model.h5'")    