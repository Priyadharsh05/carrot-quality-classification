# =====================================================
# Carrot Quality Detection using MobileNetV2
# =====================================================
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
import numpy as np
import matplotlib.pyplot as plt
import os

# -----------------------------
# 1. Parameters
# -----------------------------
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10

# -----------------------------
# 2. Data Preprocessing
# -----------------------------
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=40,
    zoom_range=0.3,
    width_shift_range=0.2,
    height_shift_range=0.2,
    brightness_range=[0.5,1.5],
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_generator = train_datagen.flow_from_directory(
    'dataset/train',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

val_generator = val_datagen.flow_from_directory(
    'dataset/val',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

print("Class Indices:", train_generator.class_indices)

# -----------------------------
# 3. Build MobileNetV2 Model
# -----------------------------

base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze base model initially
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

# -----------------------------
# 4. Compile Model
# -----------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -----------------------------
# 5. Train Model
# -----------------------------
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

# -----------------------------
# 6. Print Final Results
# -----------------------------
print("\n===== Final Results =====")
print("Training Accuracy :", round(history.history['accuracy'][-1] * 100, 2), "%")
print("Validation Accuracy :", round(history.history['val_accuracy'][-1] * 100, 2), "%")

# -----------------------------
# 7. Plot Accuracy
# -----------------------------
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(['Train', 'Validation'])
plt.savefig("accuracy_plot.png")
print("Accuracy graph saved as accuracy_plot.png")

# -----------------------------
# 8. Save Model
# -----------------------------
model.save("carrot_quality_model.keras")
print("Model saved successfully!")

# -----------------------------
# -----------------------------
# 9. Predict User Image
# -----------------------------
print("\n--- Test Your Own Image ---")

user_path = input("Enter full image path: ")

if os.path.exists(user_path):

    img = image.load_img(user_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    print("Raw Prediction Value:", prediction[0][0])

    # Get correct label mapping
    class_indices = train_generator.class_indices
    labels = dict((v, k) for k, v in class_indices.items())

    # Convert probability to class index
    predicted_index = 1 if prediction[0][0] >= 0.5 else 0
    predicted_label = labels[predicted_index]

    print("Predicted Class:", predicted_label)

    # Confidence
    confidence = prediction[0][0] if predicted_index == 1 else 1 - prediction[0][0]
    print("Confidence:", round(float(confidence) * 100, 2), "%")

else:
    print("Invalid path! Please check the image location.")