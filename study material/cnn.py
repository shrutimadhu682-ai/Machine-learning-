
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageOps

# --------------------------------
# 1. Load MNIST Dataset
# --------------------------------

(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.mnist.load_data()
)

# Normalize pixel values (0 to 1)
x_train = x_train / 255.0
x_test = x_test / 255.0

# Add channel dimension
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)


# --------------------------------
# 2. Build CNN Model
# --------------------------------

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(28, 28, 1)),

    # First Convolution Layer
    tf.keras.layers.Conv2D(
        32, (3, 3), activation='relu'
    ),

    # First Pooling Layer
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Second Convolution Layer
    tf.keras.layers.Conv2D(
        64, (3, 3), activation='relu'
    ),

    # Second Pooling Layer
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Convert feature maps into 1D vector
    tf.keras.layers.Flatten(),

    # Fully Connected Layer
    tf.keras.layers.Dense(128, activation='relu'),

    # Prevent Overfitting
    tf.keras.layers.Dropout(0.3),

    # Output Layer (Digits 0-9)
    tf.keras.layers.Dense(10, activation='softmax')
])


# --------------------------------
# 3. Compile Model
# --------------------------------

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# --------------------------------
# 4. Train CNN Model
# --------------------------------

history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1
)


# --------------------------------
# 5. Evaluate Model
# --------------------------------

loss, accuracy = model.evaluate(x_test, y_test)

print("\nTest Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")


# --------------------------------
# 6. Plot Training Accuracy
# --------------------------------

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("CNN Model Accuracy")
plt.legend()
plt.show()


# --------------------------------
# 7. Preprocess Uploaded Image
# --------------------------------

image_path = "Screenshot 2026-12-29 161722.webp"

# Open image and convert to grayscale
img = Image.open(image_path).convert("L")

# Invert image (white digit on black background)
img = ImageOps.invert(img)

# Remove background noise
img = img.point(lambda p: 255 if p > 80 else 0)

# Crop around digit
bbox = img.getbbox()

if bbox is None:
    raise ValueError("No digit detected in the uploaded image.")

img = img.crop(bbox)

# Resize while preserving aspect ratio
img.thumbnail((20, 20))

# Create 28x28 black canvas
canvas = Image.new("L", (28, 28), 0)

# Center the digit
x = (28 - img.width) // 2
y = (28 - img.height) // 2

canvas.paste(img, (x, y))

# Normalize image
input_image = np.array(canvas) / 255.0

# Reshape for CNN input
input_image = input_image.reshape(1, 28, 28, 1)


# --------------------------------
# 8. Predict Digit
# --------------------------------

prediction = model.predict(input_image)

predicted_digit = np.argmax(prediction)

confidence = np.max(prediction) * 100

print("\nPredicted Number:", predicted_digit)
print("Confidence:", round(confidence, 2), "%")


# --------------------------------
# 9. Display Uploaded Image
# --------------------------------

plt.imshow(canvas, cmap='gray')
plt.title(f"Predicted Digit: {predicted_digit}")
plt.axis("off")
plt.show()
