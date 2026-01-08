import streamlit as st
import pickle, json, os, re, traceback
import numpy as np
from scipy.sparse import hstack, csr_matrix
from typing import List

ARTIFACT_DIR = "artifacts"
REQUIRED = [
    "tfidf_vectorizer.pkl",
    "scaler.pkl",
    "best_classification_model.pkl",
    "best_regression_model.pkl",
    "feature_meta.json"
]

st.set_page_config(page_title="Problem Difficulty Predictor", page_icon="📊", layout="centered")

# UI Style
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"]{
      background: linear-gradient(180deg, #0b1226 0%, #0f172a 100%) !important;
    }

    [data-testid="stMain"] > div.block-container {
      background-color: rgba(255,255,255,0.01) !important;
      padding-top: 1.6rem;
      padding-bottom: 2rem;
      border-radius: 10px;
    }

    textarea, input[type="text"], .stTextArea>div>textarea {
      background-color: rgba(255,255,255,0.03) !important;
      color: #e5e7eb !important;
      border-radius: 10px !important;
      padding: .6rem !important;
      border: 1px solid rgba(99,102,241,0.08) !important;
    }

    div.stButton > button, .stButton button {
      background: linear-gradient(90deg,#7c6cff,#4f46e5);
      color: white;
      border-radius: 14px;
      padding: 12px 26px;
      border: none;
      font-weight: 600;
      font-size: 16px;
      box-shadow: 0 8px 24px rgba(79,70,229,0.18);
      transition: transform .15s ease, box-shadow .15s ease, filter .15s ease;
    }

    div.stButton > button:hover, .stButton button:hover {
      transform: translateY(-4px);
      box-shadow: 0 18px 42px rgba(79,70,229,0.35);
      filter: brightness(1.08);
      cursor: pointer;
    }

    h1, h2, h3, label {
      color: #f3f4f6 !important;
    }

    [data-testid="stSidebar"]{
      background-color: #07101a !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Artifacts
@st.cache_resource
def load_artifacts():
    for fn in REQUIRED:
        if not os.path.exists(os.path.join(ARTIFACT_DIR, fn)):
            raise FileNotFoundError(f"Missing artifact: {fn} in {ARTIFACT_DIR}")
    try:
        with open(os.path.join(ARTIFACT_DIR, "tfidf_vectorizer.pkl"), "rb") as f:
            tfidf = pickle.load(f)
        with open(os.path.join(ARTIFACT_DIR, "scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
        with open(os.path.join(ARTIFACT_DIR, "best_classification_model.pkl"), "rb") as f:
            clf = pickle.load(f)
        with open(os.path.join(ARTIFACT_DIR, "best_regression_model.pkl"), "rb") as f:
            reg = pickle.load(f)
        with open(os.path.join(ARTIFACT_DIR, "feature_meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as e:
        raise RuntimeError(f"Failed loading artifacts: {e}\n{traceback.format_exc()}")
    return tfidf, scaler, clf, reg, meta


try:
    tfidf, scaler, clf, reg, meta = load_artifacts()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()

NUMERIC_COLS = meta.get("numeric_feature_cols", None)
if not NUMERIC_COLS:
    st.error("feature_meta.json missing numeric_feature_cols")
    st.stop()


def extract_keywords_from_meta(cols: List[str]) -> List[str]:
    kws = []
    for c in cols:
        if c.startswith("kw_"):
            kw = c[len("kw_"):].replace("_", " ")
            kws.append(kw)
    return kws


KEYWORDS = extract_keywords_from_meta(NUMERIC_COLS)

LABEL_MAP = {v: k.capitalize() for k, v in meta.get("label_map", {"easy":0,"medium":1,"hard":2}).items()}
inv_label_map = {0: "Easy", 1: "Medium", 2: "Hard"}
if isinstance(LABEL_MAP, dict) and all(isinstance(k, int) for k in LABEL_MAP):
    inv_label_map = LABEL_MAP


#  UI
st.markdown("<h1 style='text-align:center;'>📊 Problem Difficulty Predictor</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center;color:#cbd5e1;'>Paste the problem description, input and output below. "
    "The model will predict class and numeric score.</p>",
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)
with col1:
    problem_desc = st.text_area("📝 Problem Description", height=220, placeholder="Problem statement...")
with col2:
    input_desc = st.text_area("📥 Input Description", height=220, placeholder="Input format/constraints...")
output_desc = st.text_area("📤 Output Description", height=140, placeholder="Output format...")


# Sidebar controls
max_chars = st.sidebar.number_input("Max input chars", value=20000, step=1000)
show_top_k = st.sidebar.slider("Show top TF-IDF tokens", min_value=0, max_value=10, value=5)
use_probs = st.sidebar.checkbox("Show class probabilities (if supported)", value=True)


def build_numeric_features_from_meta(text: str):
    tl = text.lower()
    values = []
    for col in NUMERIC_COLS:
        if col == "text_length":
            values.append(len(text))
        elif col == "math_symbols_count":
            values.append(len(re.findall(r"[+\-*/=<>^%]", text)))
        elif col == "latex_markers":
            v = text.count("$") + tl.count("\\(") + tl.count("\\)")
            values.append(int(v))
        elif col == "digit_count":
            values.append(len(re.findall(r"\d", text)))
        elif col.startswith("kw_"):
            kw = col[len("kw_"):].replace("_", " ")
            values.append(tl.count(kw))
        else:
            values.append(0)
    return np.array(values).reshape(1, -1)


def top_tfidf_tokens(tfidf_vector, vectorizer, top_k=5):
    arr = tfidf_vector.toarray().ravel()
    if arr.sum() == 0:
        return []
    idx = np.argsort(arr)[::-1][:top_k]
    names = vectorizer.get_feature_names_out()
    return [(names[i], float(arr[i])) for i in idx if arr[i] > 0][:top_k]


# Predict
predict_btn = st.button("🚀 Predict Difficulty", type="primary")

if predict_btn:
    full_text = " ".join([problem_desc, input_desc, output_desc]).strip()

    if not full_text:
        st.error("Please paste at least one text block.")
    elif len(full_text) > max_chars:
        st.warning(f"Input is {len(full_text)} chars long. Trimming to {max_chars}.")
        full_text = full_text[:max_chars]

    with st.spinner("Computing predictions..."):
        try:
            X_text = tfidf.transform([full_text])
            X_num = build_numeric_features_from_meta(full_text)
            X_num_scaled = scaler.transform(X_num)
            X = hstack([X_text, csr_matrix(X_num_scaled)])

            cls = clf.predict(X)[0]
            score = reg.predict(X)[0]

            probs = None
            if use_probs:
                if hasattr(clf, "predict_proba"):
                    probs = clf.predict_proba(X)[0]
                elif hasattr(clf, "decision_function"):
                    df_val = clf.decision_function(X)
                    if df_val.ndim == 1:
                        p1 = 1 / (1 + np.exp(-df_val))[0]
                        probs = np.array([1 - p1, p1])
                    else:
                        import scipy.special as sps
                        probs = sps.softmax(df_val, axis=1)[0]

            top_tokens = top_tfidf_tokens(X_text, tfidf, top_k=show_top_k) if show_top_k > 0 else []

        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.exception(traceback.format_exc())
            st.stop()

    #  Results
    st.divider()
    c1, c2 = st.columns([2,1])

    with c1:
        st.markdown(f"### 📌 Predicted Difficulty: **{inv_label_map.get(int(cls), str(cls))}**")
        st.markdown(f"#### 📈 Predicted Score: **{float(score):.2f}**")

        if probs is not None:
            classes_order = getattr(clf, "classes_", None)
            if classes_order is not None:
                st.markdown("**Class probabilities**")
                rows = {int(c): float(probs[i]) for i,c in enumerate(classes_order)}
                for idx,prob in sorted(rows.items()):
                    st.write(f"- {inv_label_map.get(int(idx),idx)}: {prob:.2%}")

    with c2:
        if top_tokens:
            st.markdown("**Top TF-IDF tokens**")
            for tok,score_val in top_tokens:
                st.write(f"- `{tok}` — {score_val:.4f}")
        else:
            st.write("No strong tokens found.")

    st.caption("Predictions computed locally using saved TF-IDF vectorizer and models.")
