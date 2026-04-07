import io
import numpy as np
import streamlit as st
from PIL import Image
from model import classify

# Set page config
st.set_page_config(page_title='AI Powered Medical Diagnosis', page_icon='🏥', layout='wide')

# Custom CSS for background and contrast
st.markdown(
   """
    <style>
        .stApp {
            background: linear-gradient(rgba(0, 0, 0, 0.6), rgba(0, 0, 0, 0.6)), 
                        url('https://media.istockphoto.com/id/1295918822/photo/uses-laptop-while-talking-with-patient-stock-photo.jpg?s=2048x2048&w=is&k=20&c=C_Av22dwc5T2AAJd6HsmddAeW5fDBilxql6yiI8_d9Y=');
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }
        .main-content {
            background: rgba(0, 0, 0, 0.7);
            padding: 30px;
            border-radius: 10px;
            color: white;
            text-align: center;
        }
        .feature-box {
            background: rgba(255, 255, 255, 0.2);
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 10px;
            color: white;
        }
        h1, h2, h3 {
            text-align: center;
            color: white;
        }
        p {
            color: white;
        }
        .upload-box {
            background: rgba(255, 255, 255, 0.2);
            padding: 20px;
            border-radius: 10px;
        }
        .book-appointment {
            background-color: #ff4b4b;
            color: white;
            font-weight: bold;
            padding: 10px 20px;
            border-radius: 5px;
            text-decoration: none;
            display: inline-block;
            margin-top: 15px;
        }
        .prediction-text {
            font-weight: bold;
            font-size: 1.2em;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# Title & Introduction
st.markdown('<div class="main-content">', unsafe_allow_html=True)
st.title('AI Powered Medical Diagnosis')
st.subheader('Revolutionizing Healthcare through Automated Image Analysis')

# Feature Descriptions
st.markdown(
    """
    <div class="feature-box">
        Detect Brain Tumors - Identifies abnormal growths that may require further examination.
    </div>
    <div class="feature-box">
        Detect Pneumonia - Recognizes lung infections that affect breathing.
    </div>
    <div class="feature-box">
        Detect Bone Fractures - Analyzes X-rays for broken bones and fractures.
    </div>
    <div class="feature-box">
        Detect Kidney Stones - Scans for mineral deposits causing pain.
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown('_**(Note: Always consult a doctor for confirmation.)**_')
st.markdown('</div>', unsafe_allow_html=True)

# File uploader
st.markdown('<div class="upload-box">', unsafe_allow_html=True)
img_upload = st.file_uploader("Upload an X-ray, MRI, or CT Scan", type=['jpg', 'png', 'jpeg'])
st.markdown('</div>', unsafe_allow_html=True)

if img_upload is not None:
    img = Image.open(io.BytesIO(img_upload.read()))
    img = img.convert('RGB')
    img = np.asarray(img)

    # Display the image in medium size
    st.image(img, caption='Uploaded Image', width=400)

    # Classification and Precautions
    c, b = classify(img)

    # Disease detection color coding
    if c in ["Normal", "No tumor detected"]:
        st.markdown(
            f"### Possible Disease Prediction: <span class='prediction-text' style='color: green;'>{c}</span>",
            unsafe_allow_html=True

        )

    elif c in ["Provide the medical imaging of the mentioned categories"]:
        st.markdown(
            f"### <span  style='color: red;'>{c}</span>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"### Possible Disease Prediction: <span class='prediction-text' style='color: red;'>{c}</span>",
            unsafe_allow_html=True
        )
        st.markdown(
            f"""
                    <a href="https://www.apollohospitals.com/doctors" target="_blank" class="book-appointment">
                        Book Doctor Appointment
                    </a>
                    """,
            unsafe_allow_html=True
        )





    if c != "Provide the medical imaging of the mentioned categories":
        st.markdown("### Recommended Precautions:")
        st.warning(b)


    # st.markdown("### Recommended Precautions:")
    # st.warning(b)

# Hide Streamlit footer
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True
)