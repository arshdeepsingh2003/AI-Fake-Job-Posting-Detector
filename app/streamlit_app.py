# =============================================================================
# app/streamlit_app.py
# AI Fake Job Posting Detector — Streamlit Web Interface
# Run:  streamlit run app/streamlit_app.py
# =============================================================================

# ── import streamlit FIRST, set_page_config IMMEDIATELY ──────────────────────
import streamlit as st

st.set_page_config(
    page_title="AI Fake Job Detector",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── All other imports AFTER set_page_config ───────────────────────────────────
import re
import string
from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from scipy.sparse import hstack, csr_matrix

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models"

# ── Hardcoded best model from notebook (model_info.json) ─────────────────────
BEST_MODEL = "xgboost"     # best_model from model_info.json
THRESHOLD  = 0.75          # best_threshold from model_info.json

# =============================================================================
# NLP helpers — zero NLTK dependency (avoids LazyCorpusLoader errors)
# =============================================================================

_STOP_WORDS = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","but","if","or","because","as","until",
    "while","of","at","by","for","with","about","against","between","into",
    "through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here",
    "there","when","where","why","how","all","both","each","few","more","most",
    "other","some","such","no","nor","not","only","own","same","so","than",
    "too","very","s","t","can","will","just","don","should","now","d","ll",
    "m","o","re","ve","y","ain","aren","couldn","didn","doesn","hadn","hasn",
    "haven","isn","ma","mightn","mustn","needn","shan","shouldn","wasn",
    "weren","won","wouldn","also","would","could","may","might","shall",
    "us","any","many","much","every","either","neither","get","got","make",
    "made","well","back","even","still","way","take","good","new","first",
    "last","long","great","little","right","next","early","best","free",
}


def _lemmatize(word: str) -> str:
    """Basic suffix-stripping lemmatizer — no NLTK required."""
    if len(word) <= 3:
        return word
    for suffix, replacement in [
        ("nesses",""), ("ments",""),  ("ings",""),  ("tion",""),
        ("sion",""),   ("ness",""),   ("ment",""),  ("able",""),
        ("ible",""),   ("ful",""),    ("ous",""),   ("ive",""),
        ("ing",""),    ("ies","y"),   ("ied","y"),  ("ers","er"),
        ("ed",""),     ("ly",""),     ("er",""),    ("es",""),
        ("s",""),
    ]:
        if word.endswith(suffix) and len(word) - len(suffix) > 2:
            return word[: len(word) - len(suffix)] + replacement
    return word


def _preprocess(text: str) -> str:
    """
    NLP pipeline — zero NLTK corpus dependency.
    lowercase → remove URLs/HTML/punct/digits → tokenize → stopwords → lemmatize
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"<.*?>", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    tokens = re.findall(r"\b[a-z]+\b", text)
    tokens = [_lemmatize(t) for t in tokens
              if t not in _STOP_WORDS and len(t) > 2]
    return " ".join(tokens)


def _run_predict(model, tfidf,
                 title="", description="", requirements="",
                 company_profile="", benefits="",
                 has_salary=0, has_logo=0, has_questions=0,
                 telecommuting=0, threshold=0.75):
    """Run inference and return a result dict."""
    raw   = f"{title} {company_profile} {description} {requirements} {benefits}"
    clean = _preprocess(raw)

    tfidf_feat = tfidf.transform([clean])
    meta_feat  = csr_matrix(np.array([[
        int(has_salary), int(has_logo), int(has_questions), int(telecommuting),
        len(description), len(requirements), len(title.split()),
    ]], dtype=float))

    X    = hstack([tfidf_feat, meta_feat])
    prob = float(model.predict_proba(X)[0][1])
    label = "FAKE" if prob >= threshold else "REAL"

    if   prob >= 0.85: risk = "VERY HIGH"
    elif prob >= 0.65: risk = "HIGH"
    elif prob >= 0.45: risk = "MODERATE"
    elif prob >= 0.25: risk = "LOW"
    else:              risk = "VERY LOW"

    return {"label": label, "probability": round(prob, 4), "risk": risk}


# =============================================================================
# Load model — cached so it loads only once per session
# =============================================================================
@st.cache_resource(show_spinner="Loading model…")
def _load_model():
    safe       = BEST_MODEL.lower().replace(" ", "_")
    model_path = MODELS_DIR / f"{safe}_model.joblib"
    tfidf_path = MODELS_DIR / "tfidf_vectorizer.joblib"

    if not model_path.exists():
        return None, None, f"Model file not found: `{model_path}`"
    if not tfidf_path.exists():
        return None, None, f"TF-IDF file not found: `{tfidf_path}`"

    try:
        model = joblib.load(model_path)
        tfidf = joblib.load(tfidf_path)
        # Quick sanity check — make sure tfidf is actually fitted
        _ = tfidf.transform(["test"])
        return model, tfidf, None
    except Exception as e:
        return None, None, str(e)


# =============================================================================
# Custom CSS
# =============================================================================
st.markdown("""
<style>
    .verdict-fake {
        background: #ffebee;
        border-left: 5px solid #f44336;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        font-size: 1.3rem;
        font-weight: 700;
        color: #c62828;
        margin-bottom: 0.8rem;
    }
    .verdict-real {
        background: #e8f5e9;
        border-left: 5px solid #4caf50;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        font-size: 1.3rem;
        font-weight: 700;
        color: #2e7d32;
        margin-bottom: 0.8rem;
    }
    .info-box {
        background: #e3f2fd;
        border-radius: 8px;
        padding: 0.8rem 1.2rem;
        font-size: 0.9rem;
        color: #1565c0;
        margin-bottom: 1rem;
    }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Load model
# =============================================================================
model, tfidf, err = _load_model()

if err:
    st.error(f"⚠️ Could not load model: {err}")
    st.markdown("""
    **To fix this:**
    1. Open `notebooks/01_eda_and_modeling.ipynb`
    2. Run all cells (especially Section 11 — Save the Best Model)
    3. Confirm `models/tfidf_vectorizer.joblib` exists
    4. Restart Streamlit
    """)
    st.stop()


# =============================================================================
# Page Header
# =============================================================================
st.markdown("# 🕵️ AI Fake Job Posting Detector")
st.markdown(
    "Instantly detect whether a job posting is **legitimate or fraudulent** "
    
)




# =============================================================================
# Tabs
# =============================================================================
tab1, tab2 = st.tabs([
    "🔍 Single Prediction",
    "📂 Batch Upload",
])


# =============================================================================
# TAB 1 — Single Prediction
# =============================================================================
with tab1:
    col_left, col_right = st.columns([1, 1], gap="large")

    # ── Input ─────────────────────────────────────────────────────────────────
    with col_left:
        st.subheader("📝 Enter Job Posting Details")

        job_title = st.text_input(
            "Job Title",
            placeholder="e.g. Senior Data Scientist",
        )
        company_profile = st.text_area(
            "Company Profile",
            placeholder="About the company…",
            height=85,
        )
        description = st.text_area(
            "Job Description  *(most important)*",
            placeholder="Full job description goes here…",
            height=170,
        )
        requirements = st.text_area(
            "Requirements",
            placeholder="Required skills, experience, qualifications…",
            height=105,
        )
        benefits = st.text_area(
            "Benefits",
            placeholder="Salary, perks, insurance, equity…",
            height=65,
        )

        st.markdown("##### 🔧 Structural Signals")
        st.caption("Check these if the job posting includes them:")
        c1, c2, c3 = st.columns(3)
        has_salary = int(c1.checkbox("Has salary range"))
        has_logo   = int(c2.checkbox("Has company logo"))
        has_qs     = int(c3.checkbox("Has screening Qs"))
        telecom    = int(st.checkbox("Remote / telecommuting role"))

        analyse_btn = st.button(
            "🔍 Analyse Posting",
            type="primary",
            use_container_width=True,
        )

    # ── Results ───────────────────────────────────────────────────────────────
    with col_right:
        st.subheader("📊 Prediction Results")

        if analyse_btn:
            if not description.strip() and not job_title.strip():
                st.warning("⚠️ Please enter at least a Job Title or Description.")
            else:
                with st.spinner("Analysing posting…"):
                    res = _run_predict(
                        model, tfidf,
                        title=job_title,
                        description=description,
                        requirements=requirements,
                        company_profile=company_profile,
                        benefits=benefits,
                        has_salary=has_salary,
                        has_logo=has_logo,
                        has_questions=has_qs,
                        telecommuting=telecom,
                        threshold=THRESHOLD,
                    )

                label = res["label"]
                prob  = res["probability"]
                risk  = res["risk"]

                # ── Verdict banner
                if label == "FAKE":
                    st.markdown(
                        '<div class="verdict-fake">'
                        '🚨 &nbsp; FRAUDULENT POSTING DETECTED'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="verdict-real">'
                        '✅ &nbsp; LEGITIMATE POSTING'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                # ── Gauge chart
                gauge_color = "#f44336" if label == "FAKE" else "#4caf50"
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=round(prob * 100, 1),
                    number={"suffix": "%", "font": {"size": 38}},
                    title={"text": "Fraud Probability", "font": {"size": 15}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar":  {"color": gauge_color},
                        "steps": [
                            {"range": [0,  25], "color": "#e8f5e9"},
                            {"range": [25, 50], "color": "#fff9c4"},
                            {"range": [50, 75], "color": "#ffe0b2"},
                            {"range": [75,100], "color": "#ffebee"},
                        ],
                        "threshold": {
                            "line": {"color": "black", "width": 3},
                            "thickness": 0.75,
                            "value": THRESHOLD * 100,
                        },
                    },
                ))
                fig.update_layout(
                    height=260,
                    margin=dict(t=35, b=5, l=10, r=10),
                )
                st.plotly_chart(fig, use_container_width=True)

                # ── Metric cards
                m1, m2, m3 = st.columns(3)
                m1.metric("Verdict",    label)
                m2.metric("Confidence", f"{prob:.1%}")
                m3.metric("Risk Level", risk)

                # ── Fraud keyword scanner
                st.markdown("##### 🔑 Keyword Analysis")
                fraud_keywords = [
                    "urgent", "guaranteed", "earn", "bank", "wire transfer",
                    "send money", "work from home", "no experience needed",
                    "unlimited earning", "act now", "registration fee",
                    "easy money", "no interview", "starter kit",
                    "limited spots", "apply immediately",
                ]
                found = [k for k in fraud_keywords if k in description.lower()]
                if found:
                    st.warning(
                        f"⚠️ **{len(found)} suspicious keyword(s) found:** "
                        f"{', '.join(found)}"
                    )
                else:
                    st.success("✅ No common fraud keywords found in description.")

        else:
            # Placeholder shown before user clicks Analyse
            st.markdown("""
            #### 👈 Fill in the job posting details and click **Analyse**

            ---
            ##### 🚩 Common Fraud Red Flags
            - Promises unusually high pay ("earn \$5,000/week guaranteed")
            - No company name, profile, or logo
            - Requests bank account or personal details
            - "No experience required" for a professional role
            - Requires an upfront registration fee
            - Excessive exclamation marks and urgency language
            - Vague or missing requirements section

            ---
            ##### ✅ Signs of a Legitimate Posting
            - Clear company name and description
            - Specific skills and qualifications listed
            - Realistic salary range provided
            - Professional language and formatting
            - Has screening questions
            """)


# =============================================================================
# TAB 2 — Batch Upload
# =============================================================================
with tab2:
    st.subheader("📂 Batch Prediction from CSV")
    st.markdown(
        "Upload a CSV with multiple job postings. "
        "Required column: **`description`**. "
        "Optional: `title`, `requirements`, `company_profile`, `benefits`, "
        "`has_salary_range`, `has_company_logo`, `has_questions`, `telecommuting`."
    )

    # Template CSV download
    template_df = pd.DataFrame({
        "title": [
            "Senior Software Engineer",
            "Work From Home — Earn \$5000/week GUARANTEED!!!",
        ],
        "description": [
            "We are looking for a Senior Software Engineer to build scalable APIs. "
            "You will work with Python, Django, and AWS. Competitive salary offered.",
            "URGENT!! Amazing opportunity!! NO experience needed!! "
            "Send your CV with \$50 registration fee. Bank wire accepted. ACT NOW!!!",
        ],
        "requirements": [
            "5+ years Python experience. BS/MS in Computer Science preferred.",
            "None!! Anyone can apply!!",
        ],
        "company_profile": [
            "Tech Corp Inc. — founded 2008, 1,200 employees, NYSE listed.",
            "",
        ],
        "benefits": [
            "Health insurance, 401k matching, flexible PTO, remote-friendly.",
            "",
        ],
    })

    st.download_button(
        label="⬇️ Download CSV Template",
        data=template_df.to_csv(index=False),
        file_name="job_postings_template.csv",
        mime="text/csv",
    )

    st.markdown("---")
    uploaded = st.file_uploader("Upload your CSV file", type=["csv"])

    if uploaded:
        df_up = pd.read_csv(uploaded)
        st.success(f"✅ Loaded **{len(df_up):,}** job postings.")
        st.dataframe(df_up.head(5), use_container_width=True)

        if st.button("🔍 Run Batch Prediction", type="primary"):
            preds, probs, risks = [], [], []
            progress_bar = st.progress(0, text="Starting predictions…")
            total = len(df_up)

            for i, row in df_up.iterrows():
                r = _run_predict(
                    model, tfidf,
                    title          = str(row.get("title", "")),
                    description    = str(row.get("description", "")),
                    requirements   = str(row.get("requirements", "")),
                    company_profile= str(row.get("company_profile", "")),
                    benefits       = str(row.get("benefits", "")),
                    has_salary     = int(row.get("has_salary_range", 0)),
                    has_logo       = int(row.get("has_company_logo", 0)),
                    has_questions  = int(row.get("has_questions", 0)),
                    telecommuting  = int(row.get("telecommuting", 0)),
                    threshold      = THRESHOLD,
                )
                preds.append(r["label"])
                probs.append(r["probability"])
                risks.append(r["risk"])
                progress_bar.progress(
                    (i + 1) / total,
                    text=f"Analysing posting {i + 1} of {total}…"
                )

            progress_bar.empty()

            # Build results dataframe
            df_out = df_up.copy()
            df_out["Verdict"]     = preds
            df_out["Probability"] = probs
            df_out["Risk Level"]  = risks

            # Summary metrics
            fake_count = (df_out["Verdict"] == "FAKE").sum()
            real_count = total - fake_count

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Total Postings",   total)
            s2.metric("🚨 Flagged Fake",  fake_count)
            s3.metric("✅ Legitimate",    real_count)
            s4.metric("Fraud Rate",       f"{fake_count/total*100:.1f}%")

            # Colour-coded table
            def _highlight(row):
                color = "#ffebee" if row["Verdict"] == "FAKE" else "#e8f5e9"
                return [f"background-color: {color}"] * len(row)

            st.dataframe(
                df_out.style
                      .apply(_highlight, axis=1)
                      .format({"Probability": "{:.3f}"}),
                use_container_width=True,
            )

            # Download results
            st.download_button(
                label="⬇️ Download Predictions CSV",
                data=df_out.to_csv(index=False),
                file_name="fake_job_predictions.csv",
                mime="text/csv",
            )