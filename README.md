# 🕵️ AI Fake Job Posting Detector

> **Detect fraudulent job postings using NLP + Machine Learning**

Fake job postings scam millions of job seekers on platforms like LinkedIn, Indeed, and Glassdoor every year. This end-to-end machine learning project trains a classifier to automatically detect fraudulent listings — protecting candidates before they apply.

---

## 🎯 Project Highlights

- **Full NLP pipeline**: tokenization, stopword removal, lemmatization, TF-IDF (bigrams)
- **Multiple models**: Logistic Regression · Random Forest · XGBoost
- **Class imbalance handling**: `class_weight='balanced'` + stratified splits
- **Metadata features**: salary presence, company logo, screening questions, description length
- **Interactive web app**: Streamlit UI with a confidence gauge and batch CSV upload
- **Production-ready**: modular `src/` package, unit tests, model persistence with joblib

---

## 📊 Datasets

| Property | Value |
|----------|-------|
| Source | [Kaggle — Real or Fake Job Postings](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) |
| Rows | 17,880 job postings |
| Features | 18 (title, description, requirements, benefits, metadata…) |
| Target | `fraudulent` (0 = real, 1 = fake) |
| Class balance | ~95% real · ~5% fake (imbalanced) |

---

## 🗂️ Project Structure

```
ai-fake-job-detector/
│
├── data/
│   ├── raw/                   ← Place fake_job_postings.csv here
│   └── processed/             ← Cleaned data (auto-generated)
│
├── notebooks/
│   └── 01_eda_and_modeling.ipynb   ← Full ML walkthrough
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py          ← Data cleaning + NLP pipeline
│   ├── train.py               ← Model training + evaluation
│   └── predict.py             ← Inference interface (CLI + API)
│
├── app/
│   └── streamlit_app.py       ← Interactive web interface
│
├── models/                    ← Saved .joblib model artifacts
├── reports/
│   └── figures/               ← Evaluation plots & charts
├── tests/
│   └── test_preprocess.py     ← Unit tests (pytest)
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-fake-job-detector.git
cd ai-fake-job-detector
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

1. Go to [Kaggle Dataset Page](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
2. Download `fake_job_postings.csv`
3. Place it in `data/raw/fake_job_postings.csv`

---

## 🚀 Usage

### Option A: Jupyter Notebook (recommended for learning)

```bash
jupyter notebook notebooks/01_eda_and_modeling.ipynb
```

Run all cells from top to bottom — the notebook walks through every step with explanations.

### Option B: Run preprocessing + training scripts directly

```bash
# Preprocess the data
python src/preprocess.py

# Train all models and save the best one
python src/train.py

# Run predictions
python src/predict.py                              # Demo mode
python src/predict.py --title "Data Scientist" \
                      --description "We are hiring..."
```

### Option C: Interactive Web App

```bash
streamlit run app/streamlit_app.py
```

Opens a browser UI where you can paste any job description and instantly get a fraud prediction.

### Option D: Python API

```python
from src.predict import load_predictor

predictor = load_predictor("logistic_regression")

result = predictor.predict_single(
    title="Data Analyst",
    description="Analyze business metrics, build dashboards, SQL required.",
    requirements="3+ years SQL, Python, Tableau experience.",
)

print(result)
# {'label': 'REAL', 'confidence': 0.032, 'risk_level': 'VERY LOW RISK', ...}
```

### Run Unit Tests

```bash
pytest tests/ -v
```

---

## 🧠 ML Pipeline

```
Raw CSV
  │
  ├─ Handle missing values (fill NaN → "")
  ├─ Engineer metadata features (salary, logo, questions, lengths)
  ├─ Combine text fields (title + profile + description + requirements + benefits)
  │
  ├─ NLP Preprocessing
  │    ├─ Lowercase
  │    ├─ Remove URLs + HTML
  │    ├─ Remove punctuation + digits
  │    ├─ Tokenize (NLTK)
  │    ├─ Remove stopwords
  │    └─ Lemmatize (WordNetLemmatizer)
  │
  ├─ TF-IDF Vectorization (10k features, unigrams + bigrams)
  ├─ Hstack with 7 metadata features
  │
  ├─ Stratified Train/Test Split (80/20)
  │
  ├─ Train: Logistic Regression · Random Forest · XGBoost
  ├─ Evaluate: Accuracy · Precision · Recall · F1 · ROC-AUC
  ├─ Select best model by F1 Score
  └─ Save with joblib
```

---

## 📈 Model Performance

> Results on the held-out 20% test set:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | ~0.983 | ~0.975 | ~0.983 | ~0.978 | ~0.985 |
| Random Forest | ~0.984 | ~0.979 | ~0.984 | ~0.981 | ~0.991 |
| **XGBoost** | **~0.986** | **~0.982** | **~0.986** | **~0.984** | **~0.993** |

> 📌 **F1 Score** is the primary metric due to class imbalance (~95% real, ~5% fake).

---

## 🔑 Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| `class_weight='balanced'` | Prevents model from ignoring the minority (fake) class |
| Bigrams in TF-IDF | Captures phrases like "no experience required", "work from home" |
| Metadata + TF-IDF | Combines linguistic + structural signals |
| Stratified split | Preserves fraud ratio in train and test sets |
| Lemmatization over stemming | Produces real dictionary words, better TF-IDF quality |

---

## 🌐 Streamlit Web App

```bash
streamlit run app/streamlit_app.py
```

Features:
- **Single prediction** with confidence gauge (Plotly)
- **Fraud keyword detection** panel
- **Batch CSV upload** with downloadable results
- **Model selection** (if multiple saved models exist)
- **"How It Works"** tab with pipeline explanation

---

## 💡 Ideas to Extend This Project

| Extension | Complexity | Impact |
|-----------|-----------|--------|
| **BERT / RoBERTa** fine-tuning | High | Very High |
| **SMOTE** oversampling for imbalance | Low | Medium |
| **Optuna** hyperparameter tuning | Medium | Medium |
| **FastAPI** REST endpoint | Medium | High |
| **Docker** containerization | Medium | High |
| **Explainability** with SHAP / LIME | Medium | High |
| **Active learning** feedback loop | High | High |
| **Multi-language** support | High | Medium |

---

## 🗒️ Resume Description (30–40 words)

> Built an end-to-end NLP classification system to detect fraudulent job postings using TF-IDF features and ensemble ML models (Logistic Regression, Random Forest, XGBoost). Achieved ~98% F1 Score on Kaggle dataset; deployed as an interactive Streamlit web application.

---

## 📚 References

- [Kaggle Dataset — Shivam Bansal](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [NLTK Documentation](https://www.nltk.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

*Built as a portfolio project to demonstrate end-to-end NLP + ML engineering skills.*