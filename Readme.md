# 🚀 Problem Difficulty Predictor — Abhinav Kumar

**Predicts:**  
- ✅ **Problem class**: Easy / Medium / Hard (classification)  
- ✅ **Problem score**: Numeric difficulty score (regression)

This repository contains a complete ML pipeline: data preprocessing, feature extraction, training, and a Streamlit web UI for inference. Models and preprocessing objects are saved so the app can run locally without retraining.

---

## 📌 Project Overview

Online coding platforms label problems with difficulty categories and numeric scores. This project automates that process: given only the textual problem statement (description + input + output), it predicts:

- Difficulty Class (Easy / Medium / Hard)  
- Difficulty Score (numeric value)

This is useful for faster problem triage and for adaptive learning systems.

---

## 📂 Dataset

- File: `problems_data.jsonl` (included in this repo)  
- Each line/row contains fields: `title`, `description`, `input_description`, `output_description`, `problem_class` (Easy/Medium/Hard), `problem_score` (numeric)

The file format is **JSON Lines (.jsonl)** — one JSON object per line.


---

## ⚙️ Approach & Feature Engineering

1. **Combine** all text fields into a single `full_text` input:
full_text = title + description + input_description + output_description
2. 
2. **Text features**
- TF-IDF vectorization (unigrams + bigrams)

3. **Hand-crafted numeric features**
- `text_length` (characters)
- `math_symbols_count` (count of `+ - * / = < > ^ %`)
- `digit_count`
- `latex_markers` (count of `$`)
- Keyword frequency features (e.g., `graph`, `dp`, `recursion`, `binary search`, `tree`, `matrix`)

4. **Final feature vector** = `[TF-IDF | numeric features]`

---

## 🤖 Models

- **Classification:** Logistic Regression (fast baseline), Linear SVM and RandomForest (toggle in training script).  
- **Regression:** Linear Regression (fast baseline), Random Forest, Gradient Boosting (toggle).

Preprocessing (TF-IDF + scaler) and trained models are saved with `pickle` in `artifacts/` and used by `app.py`.

---

## 📊 Evaluation Metrics

- **Classification:** Accuracy, Confusion Matrix, Precision / Recall / F1 (classification report)  
- **Regression:** MAE (Mean Absolute Error), RMSE (Root Mean Squared Error)

Training prints metrics and saves a `metrics.json` in `artifacts/`.

## ▶️ Steps to Run the Project Locally

1️⃣ Clone the Repository
git clone https://github.com/AbhinavKumarrr/AutoJudge-Predicting-Programming-Problem-Difficulty-.git
cd AutoJudge-Predicting-Programming-Problem-Difficulty-


2️⃣ Run the Web App 
- streamlit run app.py

---

🖥️ Web Interface Explanation

1. The Streamlit web app allows users to:
* Enter:
* Problem Title
* Problem Description
* Input Format
* Output Format

2. Click Predict Difficulty


3. The system displays:
✅ Predicted Difficulty Class
✅ Predicted Difficulty Score

▶️ Demo Video Link:
https://drive.google.com/drive/folders/14Tpb3a_Sr5GuBqEOO_q5C0Tbeg8uWMr_?usp=drive_link

---

## 👤 Author

**Name:** Abhinav Kumar  
**GitHub:** https://github.com/AbhinavKumarrr
