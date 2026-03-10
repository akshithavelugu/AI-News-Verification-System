import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="AI News Verification", layout="wide")

# ---------------- UI STYLE ----------------

# ---------------- UI STYLE ----------------
st.markdown("""
<style>
/* 1. Main Background */
.stApp {
    background: linear-gradient(135deg, #020617, #0f172a) !important;
    color: white !important;
}

/* 2. FIX THE BUTTON (The white box in your screenshot) */
div.stButton > button:first-child {
    background-color: #2563eb !important; /* Professional Blue */
    color: white !important;
    border: none !important;
    padding: 10px 24px !important;
    border-radius: 8px !important;
    width: 100% !important; /* Full width looks better in that section */
    font-weight: bold !important;
}
div.stButton > button:hover {
    background-color: #1d4ed8 !important;
    color: white !important;
}

/* 3. FIX THE TEXT AREA (Dark background even on click/focus) */
textarea {
    background-color: #111827 !important;
    color: white !important;
    border: 1px solid #1f2937 !important;
}
/* This prevents it from turning white when you click inside */
textarea:focus {
    background-color: #111827 !important;
    color: white !important;
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 1px #3b82f6 !important;
}

/* 4. FIX THE LABEL (The "Enter News Headline" text) */
.stTextArea label p {
    color: #cbd5e1 !important; /* Light grey/white */
    font-size: 16px !important;
}

/* 5. Metrics styling (Top cards) */
[data-testid="stMetricLabel"] { color: #94a3b8 !important; }
[data-testid="stMetricValue"] { color: white !important; }

/* Keep your existing card classes */
.card {
    background: #111827;
    padding: 25px;
    border-radius: 12px;
    border: 1px solid #1f2937;
    text-align: center;
}
.title { font-size:55px; font-weight:700; text-align:center; }
.section { font-size:32px; font-weight:600; margin-top:40px; margin-bottom:20px; }
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown('<div class="title">🧠 AI News Verification Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">🚀 Detect Fake News Instantly Using Machine Learning</div>', unsafe_allow_html=True)

# ---------------- DATA ----------------

fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

fake["label"] = "Fake"
true["label"] = "Real"

data = pd.concat([fake,true])

X = data["text"]
y = data["label"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

vectorizer = TfidfVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)

model = LogisticRegression()
model.fit(X_train_vec,y_train)

accuracy = model.score(vectorizer.transform(X_test),y_test)

# ---------------- METRICS DASHBOARD ----------------

m1,m2,m3,m4 = st.columns(4)

m1.metric("📰 Dataset Size", len(data))
m2.metric("🤖 AI Model", "Model")
m3.metric("📊 Accuracy", f"{round(accuracy*100,2)}%")
m4.metric("⚡ Status", "ACTIVE")

# ---------------- PROBLEM SNAPSHOT ----------------

st.markdown('<div class="section">🌍 Global Fake News Problem</div>', unsafe_allow_html=True)

p1,p2,p3 = st.columns(3)

p1.markdown("""
<div class="card">
<h2>📢</h2>
<h3>Misinformation</h3>
Millions of fake news articles circulate daily online.
</div>
""", unsafe_allow_html=True)

p2.markdown("""
<div class="card">
<h2>⚠️</h2>
<h3>Public Impact</h3>
Fake news affects elections, economy, and public opinion.
</div>
""", unsafe_allow_html=True)

p3.markdown("""
<div class="card">
<h2>🔎</h2>
<h3>Verification Need</h3>
Users need quick tools to verify news authenticity.
</div>
""", unsafe_allow_html=True)

# ---------------- ANALYZER ----------------

st.markdown('<div class="section">🔍 AI News Analyzer</div>', unsafe_allow_html=True)

st.markdown('<div class="analyzer">', unsafe_allow_html=True)

news = st.text_area("📝 Enter News Headline or Article")

analyze = st.button("🚀 Analyze News")

st.markdown('</div>', unsafe_allow_html=True)

# ---------------- PREDICTION ----------------

if analyze:

    vec = vectorizer.transform([news])

    prediction = model.predict(vec)[0]
    confidence = model.predict_proba(vec).max()

    if prediction == "Real":

        st.markdown(f"""
        <div class="real">
        ✅ REAL NEWS DETECTED<br><br>
        Confidence Score: {round(confidence*100,2)}%
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown(f"""
        <div class="fake">
        🚨 FAKE NEWS DETECTED<br><br>
        Confidence Score: {round(confidence*100,2)}%
        </div>
        """, unsafe_allow_html=True)

# ---------------- HOW AI WORKS ----------------

st.markdown('<div class="section">⚙️ How AI Detects Fake News</div>', unsafe_allow_html=True)

h1,h2,h3,h4 = st.columns(4)

h1.markdown('<div class="card">📥 Data Collection</div>', unsafe_allow_html=True)
h2.markdown('<div class="card">🧹 Text Cleaning</div>', unsafe_allow_html=True)
h3.markdown('<div class="card">📊 TF-IDF Vectorization</div>', unsafe_allow_html=True)
h4.markdown('<div class="card">🧠 ML Prediction</div>', unsafe_allow_html=True)

# ---------------- FEATURES ----------------

st.markdown('<div class="section">✨ Platform Features</div>', unsafe_allow_html=True)

f1,f2,f3,f4 = st.columns(4)

f1.markdown('<div class="card">🧠 AI Powered Detection</div>', unsafe_allow_html=True)
f2.markdown('<div class="card">⚡ Instant News Analysis</div>', unsafe_allow_html=True)
f3.markdown('<div class="card">📈 Confidence Score</div>', unsafe_allow_html=True)
f4.markdown('<div class="card">🌐 Interactive Web Interface</div>', unsafe_allow_html=True)

# ---------------- FUTURE ----------------

st.markdown('<div class="section">🚀 Future Enhancements</div>', unsafe_allow_html=True)

fs1,fs2,fs3 = st.columns(3)

fs1.markdown('<div class="card">📡 Live News API</div>', unsafe_allow_html=True)
fs2.markdown('<div class="card">🧠 Deep Learning Models</div>', unsafe_allow_html=True)
fs3.markdown('<div class="card">🌍 Multilingual Detection</div>', unsafe_allow_html=True)

# ---------------- FOOTER ----------------

st.markdown("---")
st.caption("🏆 Hackathon Project | AI Fake News Detection System")