"""
Fashion MNIST Image Classification
------------------------------------
Project: Fashion MNIST Classification using CNN (Convolutional Neural Network)

Dataset: Fashion MNIST (built into TensorFlow/Keras - no download needed!)
- 60,000 training images, 10,000 test images
- 28x28 grayscale images of clothing items
- 10 classes: T-shirt/top, Trouser, Pullover, Dress, Coat,
  Sandal, Shirt, Sneaker, Bag, Ankle boot

How to run:
1. pip install tensorflow matplotlib numpy
2. python fashion_mnist_classification.py

This will train a CNN and save:
- accuracy/loss graphs (training_history.png)
- sample predictions (predictions.png)
- confusion matrix (confusion_matrix.png)
- the trained model (fashion_mnist_model.h5)
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix
import seaborn as sns

# ---------------------------------------------------------
# 1. Load the Fashion MNIST dataset (comes built into Keras)
# ---------------------------------------------------------
print("Loading Fashion MNIST dataset...")
(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

print(f"Training data shape: {x_train.shape}")
print(f"Test data shape: {x_test.shape}")

# ---------------------------------------------------------
# 2. Preprocess the data
# ---------------------------------------------------------
# Normalize pixel values to range 0-1
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Reshape to add channel dimension (needed for CNN): (28,28) -> (28,28,1)
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

# ---------------------------------------------------------
# 3. Build the CNN model
# ---------------------------------------------------------
model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),

    layers.Conv2D(32, kernel_size=3, activation="relu"),
    layers.MaxPooling2D(pool_size=2),

    layers.Conv2D(64, kernel_size=3, activation="relu"),
    layers.MaxPooling2D(pool_size=2),

    layers.Flatten(),
    layers.Dropout(0.3),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax")  # 10 output classes
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ---------------------------------------------------------
# 4. Train the model
# ---------------------------------------------------------
print("\nTraining the model...")
history = model.fit(
    x_train, y_train,
    epochs=8,
    batch_size=64,
    validation_split=0.1
)

# ---------------------------------------------------------
# 5. Evaluate on test data
# ---------------------------------------------------------
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc*100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# ---------------------------------------------------------
# 6. Plot training history (accuracy & loss)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history['accuracy'], label='Train Accuracy')
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
axes[0].set_title('Model Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()

axes[1].plot(history.history['loss'], label='Train Loss')
axes[1].plot(history.history['val_loss'], label='Validation Loss')
axes[1].set_title('Model Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()

plt.tight_layout()
plt.savefig('training_history.png', dpi=150)
print("Saved training_history.png")

# ---------------------------------------------------------
# 7. Show sample predictions
# ---------------------------------------------------------
predictions = model.predict(x_test[:15])
predicted_labels = np.argmax(predictions, axis=1)

plt.figure(figsize=(15, 8))
for i in range(15):
    plt.subplot(3, 5, i + 1)
    # interpolation='bilinear' smooths out the blocky pixels for a clearer look
    plt.imshow(x_test[i].squeeze(), cmap='gray', interpolation='bilinear')
    true_label = class_names[y_test[i]]
    pred_label = class_names[predicted_labels[i]]
    color = 'green' if true_label == pred_label else 'red'
    plt.title(f"{pred_label}", color=color, fontsize=11, fontweight='bold')
    plt.axis('off')
plt.suptitle("Predictions (Green = Correct, Red = Wrong)", fontsize=14)
plt.tight_layout()
plt.savefig('predictions.png', dpi=300)  # higher dpi = sharper saved image
print("Saved predictions.png")

# ---------------------------------------------------------
# 8. Confusion matrix
# ---------------------------------------------------------
y_pred_all = np.argmax(model.predict(x_test), axis=1)
cm = confusion_matrix(y_test, y_pred_all)

plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
print("Saved confusion_matrix.png")

# ---------------------------------------------------------
# 9. Save the trained model
# ---------------------------------------------------------
model.save('fashion_mnist_model.h5')
print("Saved fashion_mnist_model.h5")

print("\nDone! All outputs saved in current folder.")

# ---------------------------------------------------------
# 10. Predict on YOUR OWN uploaded image
# ---------------------------------------------------------
# If running in Google Colab, this lets you upload a photo
# (e.g. a picture of a shoe, shirt, bag, etc.) and the model
# will predict which of the 10 categories it belongs to.

from PIL import Image

def predict_uploaded_image(image_path):
    """
    Takes the path to an image file, preprocesses it to match
    Fashion MNIST format (28x28 grayscale), and predicts its class.
    """
    img = Image.open(image_path).convert('L')          # convert to grayscale
    img = img.resize((28, 28))                          # resize to 28x28

    img_array = np.array(img).astype("float32") / 255.0

    # Fashion MNIST has light clothing on a DARK background.
    # Most real photos have dark clothing on a LIGHT background,
    # so invert the colors for a better match.
    img_array = 1.0 - img_array

    img_array = np.expand_dims(img_array, axis=(0, -1))  # shape (1,28,28,1)

    pred = model.predict(img_array)
    predicted_class = class_names[np.argmax(pred)]
    confidence = np.max(pred) * 100

    plt.figure(figsize=(3, 3))
    plt.imshow(img_array.squeeze(), cmap='gray')
    plt.title(f"{predicted_class} ({confidence:.1f}%)")
    plt.axis('off')
    plt.savefig('my_upload_prediction.png', dpi=150)
    plt.show()

    print(f"\nPrediction: {predicted_class}  |  Confidence: {confidence:.1f}%")
    return predicted_class, confidence


# --- Option A: Running in Google Colab ---
# Uncomment these lines to upload a photo from your computer:
#
from google.colab import files
uploaded = files.upload()                    # click "Choose Files" and pick your image
image_path = list(uploaded.keys())[0]         # gets the uploaded file's name
predict_uploaded_image(image_path)

# --- Option B: Running locally (script/Jupyter) ---
# Just put an image file (e.g. "my_shoe.jpg") in the same folder
# and uncomment the line below with the correct filename:
#
# predict_uploaded_image("my_shoe.jpg")
