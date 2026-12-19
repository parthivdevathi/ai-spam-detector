# 🛡️ NEXUS AI
## Intelligent SMS Spam Detection System

NEXUS AI is a machine-learning-based application designed to identify spam and genuine SMS messages using Natural Language Processing (NLP).

### 🚀 Project Overview
This project uses machine learning to classify SMS messages into two categories:
- **Spam:** Unwanted or suspicious messages.
- **Ham:** Genuine or normal messages.

### 🛠️ Technologies Used
- Python
- Streamlit
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Pandas

### ✨ Features
- SMS message classification
- Spam and genuine message detection
- Machine learning-based predictions
- Interactive Streamlit interface
- Message analysis

### 📂 Project Files
- `app.py` – Streamlit web application
- `train_model.py` – Machine learning model training
- `prepare_data.py` – Dataset preparation
- `spam_model.pkl` – Trained classification model
- `vectorizer.pkl` – TF-IDF vectorizer
- `sms_dataset.csv` – Prepared SMS dataset

### 📊 Dataset
The project uses the SMS Spam Collection dataset, containing 5,572 labelled SMS messages.

### ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/parthivdevathi/ai-spam-detector.git
```

**2. Open the project folder**

```bash
cd ai-spam-detector
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
python -m streamlit run app.py
```

### 🤖 Machine Learning Algorithm
- TF-IDF for text feature extraction.
- Multinomial Naive Bayes for SMS classification.

### 🎓 Project Information
**Project Name:** NEXUS AI  
**Project Type:** College Mini Project  
**Domain:** Artificial Intelligence and Machine Learning

---

Developed as a college mini project using Python and Machine Learning.