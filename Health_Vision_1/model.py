import tensorflow as tf
import cv2
import numpy as np
import streamlit as st

def classify(img):
    im = img
    lt = ["other", "Bone", "Brain","eye", "kidney", "chest"]
    im = cv2.resize(im, (52, 52))

    model = tf.keras.models.load_model("all-in-one.h5", compile=False)
    result = model.predict(np.array([im]))
    a = np.argmax(result)

    print("Model Prediction Output:", result)  # Debugging statement
    print("Predicted Class:", lt[a])

    c = ""
    b = ""

    if a == 0:
        c = "Provide the medical imaging of the mentioned categories"
        b = ""
    elif a == 1:
        c, b = bone_net(im)
    elif a == 2:
        c, b = brain_net(im)
    elif a == 4:
        c, b = kidney_net(im)
    elif a == 5:
        c, b = chest_net(im)
    else:
        c = "Unknown"
        b = "No additional information available"

    print(f"Returning: c={c}, b={b}")  # Debugging output
    return c, b

def bone_net(img):
    lt = ["Normal", "Fractured"]
    model_path = r"C:\\Users\\HP\\Capstone\\Health_Vision_1\\Health_Vision_1\\Health_Vision_1\\fracture.h5"
    model = tf.keras.models.load_model(model_path, compile=False)
    result = model.predict(np.array([img]))
    ans = np.argmax(result)
    c = ""
    b = ""
    if ans == 0:
        c = "Normal"
        b = "There is no bone fracture detected."
    if ans == 1:
        c = "Fractured"
        b = "There is a bone fracture. Consult a doctor immediately. Apply ice to the affected area to reduce swelling and pain."
    return c, b

def brain_net(img):
    lt = ['pituitary', 'notumor', 'meningioma', 'glioma']
    model = tf.keras.models.load_model("brain.h5", compile=False)
    result = model.predict(np.array([img]))
    ans = np.argmax(result)
    c = ""
    b = ""
    if ans == 3:
        b = "Glioma: Can range from low-grade (mild) to high-grade (severe)."
        c = "Avoid activities that could cause head injury, such as contact sports."
    if ans == 2:
        b = "Meningioma: Most are low-grade."
        c = "Be aware of potential symptoms, such as headaches or vision changes."
    if ans == 1:
        b = "No tumor detected"
        c = "No tumor detected. Follow healthy lifestyle habits."
    if ans == 0:
        b = "Pituitary: Can be either benign or malignant."
        c = "Work with a healthcare provider to manage underlying conditions."
    return b, c

def chest_net(img):
    lt = ['PNEUMONIA', 'NORMAL']
    model = tf.keras.models.load_model("chest.h5", compile=False)
    result = model.predict(np.array([img]))
    ans = np.argmax(result)
    d = ""
    e = ""
    if ans == 0:
        d = "Might be pneumonia."
        e = "Vaccination is the best protection against pneumonia."
    if ans == 1:
        d = "Normal"
        e = "Practice good hygiene by washing hands frequently."
    return d, e

def kidney_net(img):
    lt = ['Cyst', 'Tumor', 'Stone', 'Normal']
    model = tf.keras.models.load_model("kidney.h5", compile=False)
    result = model.predict(np.array([img]))
    ans = np.argmax(result)
    h = ""
    i = ""
    if ans == 0:
        h = "Cyst"
        i = "Avoid alcohol and maintain a healthy weight."
    if ans == 1:
        h = "Tumor"
        i = "Quit smoking and maintain a healthy diet."
    if ans == 2:
        h = "Stone"
        i = "Drink plenty of water and limit salt intake."
    if ans == 3:
        h = "Normal"
        i = "You are in normal condition. Stay safe."
    return h, i
