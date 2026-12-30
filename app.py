
from pathlib import Path

import streamlit as st
import tensorflow as tf

from leaf import LABELS, decide, load_config, load_image


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

ARTIFACTS = Path(__file__).parent / "artifacts"

st.set_page_config(
    page_title="Groundnut Leaf Checker",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)



# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    /* Main application background and default text */
    .stApp {
        background-color: #F7FAF7;
        color: #26382B;
    }

    /* Main content text */
    .stApp p,
    .stApp label,
    .stApp span,
    .stApp li,
    .stApp small {
        color: #26382B;
    }

    /* Headings */
    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp h4 {
        color: #176B38 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #E8F3E9;
    }

    [data-testid="stSidebar"] * {
        color: #24452D !important;
    }

    /* Sidebar radio selection */
    [data-testid="stSidebar"] [role="radio"] {
        color: #24452D !important;
    }

    /* File uploader */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #FFFFFF !important;
        border: 2px dashed #8BB99A !important;
        border-radius: 12px;
    }

    /* Prediction result */
    .prediction-success {
    background-color: #DFF3E4 !important;
    color: #14532D !important;
    border: 1px solid #A7D8B3;
    border-left: 6px solid #218838;
    padding: 18px 22px;
    border-radius: 12px;
    margin: 12px 0;
    font-size: 1.2rem;
    font-weight: 600;
    }

    .prediction-success * {
    color: #14532D !important;
    }

    [data-testid="stFileUploaderDropzone"] * {
        color: #26382B !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background-color: #216B38 !important;
        color: #FFFFFF !important;
        border: none;
    }

    /* Buttons */
    .stButton button {
        background-color: #216B38;
        color: #FFFFFF !important;
        border-radius: 8px;
        border: none;
    }

    .stButton button:hover {
        background-color: #174D2A;
        color: #FFFFFF !important;
    }

    /* Information cards */
    .info-card {
        background-color: #FFFFFF;
        color: #26382B !important;
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #32834B;
        margin-bottom: 15px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }

    .info-card strong {
        color: #176B38 !important;
    }

    /* Main title */
    .main-title {
        color: #176B38 !important;
        font-size: 2.5rem;
        font-weight: 700;
    }

    .subtitle {
        color: #526B59 !important;
        font-size: 1.05rem;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #647568 !important;
        font-size: 0.85rem;
        padding: 20px 0;
    }

    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #176B38 !important;
    }

    /* Progress bar */
    [data-testid="stProgressBar"] > div {
        background-color: #DCEBDD;
    }

    /* Alerts */
    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    /* Divider */
    hr {
        border-color: #C6D8C9;
    }


/* Information message */
.notice-info {
    background-color: #E5F1FF !important;
    color: #174477 !important;
    border-left: 5px solid #3478C8;
    padding: 16px 20px;
    border-radius: 10px;
    margin: 15px 0;
}

.notice-info p {
    color: #174477 !important;
}

/* Warning and disclaimer message */
.notice-warning {
    background-color: #FFF4D6 !important;
    color: #674B0C !important;
    border-left: 5px solid #D69E25;
    padding: 18px 20px;
    border-radius: 10px;
    margin: 15px 0;
}

.notice-warning p {
    color: #674B0C !important;
}



</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:
    st.markdown("# 🌿 Groundnut")
    st.markdown("### Leaf Checker")
    st.caption("Deep Learning Image Classification")

    st.divider()

    page = st.radio(
    "Navigation",
    [
        "Home",
        "About Project",
        "Technologies",
        "Future Scope",
        "Disclaimer & Credits"
    ],
    label_visibility="collapsed"
)

    st.divider()

    st.markdown("**Developed by**")
    st.write("Basiru Mbye")

    st.caption("Educational Deep Learning Project")


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        ARTIFACTS / "model.keras",
        compile=False
    )
    config = load_config(ARTIFACTS)
    return model, config


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.markdown(
        '<div class="main-title">🌿 Groundnut Leaf Checker</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">An image classification application '
        'for identifying groundnut leaf conditions.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown("""
    Upload a photograph of a groundnut leaf to let the trained
    Deep Learning model analyse it.
    """)

    if not (ARTIFACTS / "model.keras").exists():
        st.error(
            "No trained model found. Please place model.keras "
            "inside the artifacts folder."
        )
        st.stop()

    try:
        model, config = load_model()
    except Exception as error:
        st.error(f"Unable to load the trained model: {error}")
        st.stop()

    if config.get("quick_trial"):
        st.warning(
            "This is a quick-trial model. Do not rely on its predictions."
        )

    st.divider()

    st.subheader("Upload a Groundnut Leaf Image")

    upload = st.file_uploader(
        "Choose a leaf photograph",
        type=["jpg", "jpeg", "png"],
        help="Upload one clear groundnut leaf image in good lighting."
    )

    if upload is not None:
        try:
            pixels = load_image(upload)
        except Exception:
            st.error("That file could not be read as an image.")
            st.stop()

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.markdown("### Uploaded Image")
            st.image(upload, use_container_width=True)

        with col2:
            st.markdown("### Prediction Results")

            with st.spinner("Analysing the leaf image..."):
                probabilities = model.predict(
                    pixels[None],
                    verbose=0
                )[0]

            label, score = decide(
                probabilities,
                config["threshold"]
            )

            if label is None:
                st.warning(
                    "**Not sure.** Try uploading a clearer photograph "
                    "or consult an agriculture officer."
                )
            else:
                st.markdown(
              f"""
               <div class="prediction-success">
            🌿 Likely: {LABELS[label]}
              </div>
                 """,
              unsafe_allow_html=True
              )
                

            st.markdown("#### Class Probabilities")

            for name, probability in zip(
                config["classes"],
                probabilities
            ):
                st.progress(
                    float(probability),
                    text=f"{LABELS[name]}: {probability:.1%}"
                )

    else:
        st.markdown("""
<div class="notice-info">
    <strong>Getting Started</strong><br>
    Upload a groundnut leaf image to get started.
</div>
""", unsafe_allow_html=True)
       

    st.divider()

    st.caption(
        "The model is designed to classify Healthy, Leaf Spot, and Rust."
    )


# --------------------------------------------------
# ABOUT PROJECT PAGE
# --------------------------------------------------

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About the Project</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.subheader("What is Groundnut Leaf Checker?")

    st.write("""
    Groundnut Leaf Checker is a Deep Learning-based image classification
    project developed to identify three categories of groundnut leaves:

    - **Healthy:** Groundnut leaves without the targeted disease symptoms.
    - **Leaf Spot:** Leaves showing characteristics associated with leaf spot.
    - **Rust:** Leaves showing characteristics associated with rust disease.

    The application allows users to upload a leaf photograph and receive
    a prediction from a trained image classification model.
    """)

    st.divider()

    st.subheader("How Does It Work?")

    st.write("""
    The application follows a series of steps to analyse an uploaded image.
    """)

    steps = [
        (
            "1. Image Upload",
            "The user uploads a photograph of a groundnut leaf."
        ),
        (
            "2. Image Preprocessing",
            "The uploaded image is processed and prepared for the model."
        ),
        (
            "3. Model Analysis",
            "The trained MobileNetV3Small model analyses the image "
            "and extracts relevant visual features."
        ),
        (
            "4. Classification",
            "The model generates prediction probabilities for "
            "Healthy, Leaf Spot, and Rust."
        ),
        (
            "5. Prediction Display",
            "The application displays the predicted class, confidence "
            "score, and probability distribution."
        )
    ]

    for heading, description in steps:
        st.markdown(
            f"""
            <div class="info-card">
                <strong>{heading}</strong><br>
                {description}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.subheader("Project Objective")

    st.write("""
    The main objective of this project is to gain practical experience
    in Deep Learning, image classification, model deployment, and the
    integration of trained machine learning models into interactive
    web applications.
    """)


# --------------------------------------------------
# TECHNOLOGIES PAGE
# --------------------------------------------------

elif page == "Technologies":

    st.markdown(
        '<div class="main-title">Technologies Used</div>',
        unsafe_allow_html=True
    )

    st.write("""
    The project combines Python-based Deep Learning tools and
    web application technologies.
    """)

    technologies = [
        (
            "Python",
            "The primary programming language used to develop "
            "the project."
        ),
        (
            "TensorFlow",
            "A Deep Learning framework used to load and run "
            "the trained neural network."
        ),
        (
            "Keras",
            "Used for working with the Deep Learning model "
            "and its architecture."
        ),
        (
            "MobileNetV3Small",
            "The lightweight convolutional neural network "
            "architecture used for image classification."
        ),
        (
            "Streamlit",
            "Used to build the interactive web application "
            "and its user interface."
        ),
        (
            "Google Colab",
            "Used as the cloud environment for model training."
        )
    ]

    for technology, description in technologies:
        st.markdown(
            f"""
            <div class="info-card">
                <strong>{technology}</strong><br>
                {description}
            </div>
            """,
            unsafe_allow_html=True
        )




# --------------------------------------------------
# FUTURE SCOPE PAGE
# --------------------------------------------------

elif page == "Future Scope":

    st.markdown(
        '<div class="main-title">Future Scope</div>',
        unsafe_allow_html=True
    )

    st.write("""
    Although the current application demonstrates the use of Deep
    Learning for groundnut leaf classification, several improvements
    can be explored in future versions.
    """)

    future_ideas = [
        (
            "1. Non-Leaf Image Validation",
            "Introduce an image validation mechanism to identify "
            "whether an uploaded image contains a groundnut leaf "
            "before performing disease classification."
        ),
        (
            "2. Expanded Disease Classification",
            "Extend the model to recognise additional groundnut "
            "diseases and leaf conditions using a larger and more "
            "diverse dataset."
        ),
        (
            "3. Improved Dataset",
            "Collect more images under different lighting conditions, "
            "backgrounds, angles, and stages of disease development "
            "to improve model generalisation."
        ),
        (
            "4. Model Explainability",
            "Explore techniques such as Grad-CAM to highlight the "
            "image regions that influence the model's predictions."
        ),
        (
            "5. Prediction Confidence and Validation",
            "Improve confidence-based rejection mechanisms to reduce "
            "unreliable predictions and identify uncertain inputs."
        ),
        (
            "6. Mobile Application Deployment",
            "Explore deploying the trained model in a mobile-friendly "
            "application so that users can analyse leaf images "
            "in the field."
        ),
        (
            "7. Performance Optimisation",
            "Investigate model optimisation techniques such as "
            "quantisation to improve inference speed and reduce "
            "deployment requirements."
        )
    ]

    for heading, description in future_ideas:
        st.markdown(
            f"""
            <div class="info-card">
                <strong>{heading}</strong><br>
                {description}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.subheader("Long-Term Goal")

    st.write("""
    The long-term goal is to develop a more reliable and practical
    groundnut leaf analysis system that can validate uploaded images,
    recognise a wider range of diseases, and support users with
    informative predictions.
    """)



# --------------------------------------------------
# DISCLAIMER & CREDITS PAGE
# --------------------------------------------------

elif page == "Disclaimer & Credits":

    st.markdown(
        '<div class="main-title">Disclaimer & Credits</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.subheader("Educational Disclaimer")

    st.markdown("""
    <div class="notice-warning">
        <h4>Educational Disclaimer</h4>
        <p>
            This application is developed strictly for educational and
            learning purposes.
        </p>
        <p>
            It is a student practice project and is not intended to provide
            professional agricultural diagnosis or advice. Predictions may
            be inaccurate and should not be used as the sole basis for
            agricultural decisions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Developer")

    st.markdown("""
    <div class="notice-info">
        <strong>Basiru Mbye</strong>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="notice-info">
        <p>This project was developed as a practical exercise to explore
        Deep Learning frameworks, particularly KERAS and TENSORFLOW.</p>
        <p>It also provided an opportunity to learn how trained image
        classification models can be integrated into a web application
        using Streamlit.</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Generative AI Acknowledgement")

    st.write("""
    Generative AI tools were used as supporting development assistants
    throughout this project. These tools helped with coding guidance,
    debugging, explanations, and development support.
    """)

    st.markdown("""
    - **Claude Sonnet** – AI-assisted development and guidance.
    - **ChatGPT (GPT-6)** – AI-assisted coding guidance, explanations,
      and debugging support.
    """)

    st.divider()

    st.subheader("Final Note")

    st.write("""
    This project represents a learning experience in applying
    Deep Learning concepts to a practical image classification problem.
    """)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        🌿 Groundnut Leaf Checker |
        Developed by Basiru Mbye |
        Educational Project
    </div>
    """,
    unsafe_allow_html=True
)
