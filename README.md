
# 🌿 Groundnut Leaf Checker

A Deep Learning-based image classification web application designed to identify three categories of groundnut leaves: Healthy, Leaf Spot, and Rust.

Built using Python, TensorFlow, Keras, and Streamlit.

## About the Project

Groundnut Leaf Checker is an educational project developed to explore Deep Learning and image classification using a practical agricultural use case.

Users can upload a groundnut leaf photograph, and the trained model analyses the image to predict its category.

### Supported Classes

- **Healthy** – Healthy groundnut leaves.
- **Leaf Spot** – Groundnut leaves showing leaf spot symptoms.
- **Rust** – Groundnut leaves showing rust symptoms.

## How It Works

1. The user uploads a groundnut leaf image.
2. The application preprocesses the image.
3. The trained MobileNetV3Small model analyses the image.
4. The model generates probabilities for the three classes.
5. The application displays the predicted category and confidence score.
6. If the prediction confidence is below the configured threshold, the application displays an uncertainty warning.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep Learning framework |
| Keras | Model development and loading |
| MobileNetV3Small | Image classification architecture |
| Streamlit | Web application interface |
| Google Colab | Model training environment |

## 📁 Project Structure

```text
groundnut-leaf-checker/
│
├── app.py
├── leaf.py
├── train.py
├── README.md
├── requirements.txt
│
├── artifacts/
│   ├── model.keras
│   ├── config.json
│   ├── metrics.json
│   └── other evaluation files
│
└── .gitignore
```

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd groundnut-leaf-checker
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

On Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Future Scope

Potential improvements include:

- Non-leaf image validation.
- Expanded groundnut disease classification.
- A larger and more diverse training dataset.
- Improved prediction confidence and rejection mechanisms.
- Model explainability using Grad-CAM.
- Mobile application deployment.
- Model optimisation for faster inference.

## ⚠️ Disclaimer

This application is developed strictly for educational and learning purposes.

It is a student practice project and is not intended to provide professional agricultural diagnosis or advice. Predictions may be inaccurate and should not be used as the sole basis for agricultural decisions.

## Developer

**Basiru Mbye**

Developed as a practical exercise to explore Deep Learning frameworks, particularly TensorFlow and Keras, and the deployment of trained image classification models.

## 🤖 Generative AI Acknowledgement

Generative AI tools were used as supporting development assistants during this project, including:

- Claude Sonnet
- ChatGPT (GPT-6)

They assisted with coding guidance, debugging, explanations, and development support.

---

**Groundnut Leaf Checker – An Educational Deep Learning Project.**
