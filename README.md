# Spam Detection System 🚀

This project is a machine learning-based spam detection system that classifies SMS messages as **Spam** or **Not Spam (Ham)** using Natural Language Processing (NLP) and the Multinomial Naive Bayes algorithm.

---

## 📌 Overview

The goal of this project is to build a practical spam classifier with a user-friendly interface. The system follows a standard machine learning pipeline:

- **Text Preprocessing:** Cleaning and normalizing raw text  
- **Feature Extraction:** Converting text into numerical data  
- **Model Training:** Using Naive Bayes for efficient classification  
- **Deployment:** Real-time prediction through a Streamlit UI  

---

## 📁 Project Structure
├── app.py # Streamlit web application interface
├── spam_classifier.py # Model training and text preprocessing logic
├── sms.tsv # Dataset (SMS Spam Collection)
├── .gitignore # Files to exclude from Git (venv, pycache)
└── README.md # Project documentation

---

## ⚙️ Features

- **Text Cleaning:** Converts text to lowercase and removes punctuation  
- **Stopword Removal:** Removes common English words using NLTK  
- **Vectorization:** Converts text into numerical features using CountVectorizer  
- **Efficient Classification:** Uses Multinomial Naive Bayes  
- **Interactive UI:** Real-time web interface built with Streamlit  

---

## 🧠 Model & Technologies

- **Language:** Python  
- **Libraries:** Pandas, Scikit-learn, NLTK  
- **Web Framework:** Streamlit  
- **Algorithm:** Multinomial Naive Bayes  

---

## 📷 Example

### 🔴 Spam Message Detection
![Spam Detection Result](Screenshot%202026-04-09%20144555.png)

### 🟢 Normal Message Detection
![Ham Detection Result](Screenshot%202026-04-09%20144520.png)

---

## 🚀 Getting Started

### 1. Install Dependencies

```bash
pip install pandas scikit-learn nltk streamlit
```

---

### 2. Run the Application

```bash
streamlit run app.py
```

### 👨‍💻 Author

Pavan Gudi