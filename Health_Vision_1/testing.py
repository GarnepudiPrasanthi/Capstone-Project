import tensorflow as tf
import cv2
import numpy as np

# Load the primary classification model
main_model = tf.keras.models.load_model("all-in-one.h5", compile=False)

# Load individual category models
models = {
    "Bone": tf.keras.models.load_model("fracture.h5", compile=False),
    "Brain": tf.keras.models.load_model("brain.h5", compile=False),
    "Eye": tf.keras.models.load_model("eye.h5", compile=False),
    "Kidney": tf.keras.models.load_model("kidney.h5", compile=False),
    "Chest": tf.keras.models.load_model("chest.h5", compile=False),
    "Skin": tf.keras.models.load_model("skindisease.h5", compile=False),
}

# Define categories
categories = ["Other", "Bone", "Brain", "Eye", "Kidney", "Chest", "Skin"]

# Function to classify the image
def classify_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (52, 52))  # Resize image to match the model input size
    img = img / 255.0  # Normalize
    img = np.expand_dims(img, axis=0)  # Expand dimensions for model input

    # Step 1: Predict category
    category_prediction = main_model.predict(img)
    category_index = np.argmax(category_prediction)
    category_name = categories[category_index]

    if category_name == "Other":
        return "Invalid image. Please provide a medical image."

    # Step 2: Pass image to respective model
    specialized_model = models[category_name]
    detailed_prediction = specialized_model.predict(img)
    disease_index = np.argmax(detailed_prediction)

    # Step 3: Map disease index to labels
    disease_labels = {
        "Bone": ["Normal", "Fractured"],
        "Brain": ["Pituitary", "No Tumor", "Meningioma", "Glioma"],
        "Eye": ["Glaucoma", "Normal", "Diabetic Retinopathy", "Cataract"],
        "Kidney": ["Cyst", "Tumor", "Stone", "Normal"],
        "Chest": ["Pneumonia", "Normal"],
        "Skin": ["Acne", "Melanoma", "Peeling Skin", "Ringworm", "Vitiligo"]
    }

    disease_name = disease_labels[category_name][disease_index]

    return f"Category: {category_name}\nPrediction: {disease_name}"

# Test with an image
image_path = r'C:\Users\manoj\Downloads\Health vision testing data\bone fracture.jpg'

result = classify_image(image_path)
print(result)
