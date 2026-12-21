
import streamlit as st
import pandas as pd
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from functools import lru_cache
from pathlib import Path

# Sayfa ayarları
st.set_page_config(
    page_title="Amazon AI Review Intelligence",
    page_icon="⭐",
    layout="wide"
)

# ==================== TASARIM ====================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(ellipse at top right, #35465a 0%, transparent 50%),
        radial-gradient(ellipse at bottom left, #263b50 0%, transparent 50%),
        linear-gradient(135deg, #0b111b, #131921, #232f3e);
    color: #ffffff;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3, p, label {
    color: #ffffff !important;
}

.hero {
    background: linear-gradient(120deg, #232f3e, #101820);
    border: 1px solid #ff9900;
    border-radius: 22px;
    padding: 40px 25px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.35);
}

.hero-title {
    color: #ff9900;
    font-size: clamp(28px, 4vw, 45px);
    font-weight: 800;
}

.hero-subtitle {
    color: white;
    font-size: 24px;
    margin-top: 8px;
}

.hero-description {
    color: #aab9cc;
    font-size: 14px;
    letter-spacing: 2px;
    margin-top: 15px;
}

.electronics {
    font-size: 40px;
    letter-spacing: 15px;
    margin: 20px 0;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #293b50, #1d2939);
    padding: 25px 18px;
    border: 1px solid #a96b12;
    border-radius: 16px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.25);
}

[data-testid="stMetricValue"] {
    color: #ffb340 !important;
    font-weight: bold;
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
}

.stTextArea textarea {
    background-color: #f8fafc;
    color: #131921;
    border: 2px solid #ff9900;
    border-radius: 12px;
    font-size: 16px;
}

.stButton > button {
    background: linear-gradient(90deg, #ff9900, #ffb84d);
    color: #131921 !important;
    font-size: 18px;
    font-weight: 800;
    width: 100%;
    min-height: 55px;
    border: none;
    border-radius: 12px;
    box-shadow: 0 5px 20px rgba(255,153,0,0.25);
}

.stButton > button:hover {
    background: #ffc266;
    color: #131921 !important;
    border: none;
}

.result-card {
    background: linear-gradient(135deg, #232f3e, #182334);
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    margin: 20px 0;
}

.rating-number {
    font-size: 48px;
    font-weight: 800;
    color: white;
}

.stars {
    font-size: 45px;
    letter-spacing: 7px;
}

.probability-track {
    height: 12px;
    background-color: #37475a;
    border-radius: 10px;
    overflow: hidden;
    margin: 8px 0 20px 0;
}

.footer {
    text-align: center;
    color: #94a3b8;
    padding: 25px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# ==================== MODEL YÜKLEME ====================

@st.cache_resource
def load_resources():
    path = Path(__file__).parent  # Proje klasörünü belirle
    model = joblib.load(path / "model.pkl")  # Modeli yükle
    tfidf = joblib.load(path / "tfidf.pkl")  # TF-IDF nesnesini yükle

    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)

    return model, tfidf

model, tfidf = load_resources()

# ==================== STOPWORDS ====================

stop_words = set(stopwords.words("english"))
keep_words = {"no", "not", "never", "nor"}
stop_words = stop_words - keep_words

# ==================== LEMMATIZATION ====================

lemmatizer = WordNetLemmatizer()

@lru_cache(maxsize=None)
def kok_bul(w):
    w = lemmatizer.lemmatize(w, pos="v")
    w = lemmatizer.lemmatize(w, pos="n")
    return lemmatizer.lemmatize(w, pos="a")

# ==================== METİN TEMİZLEME ====================

def temizle(yorum):
    yorum = pd.Series([yorum])

    yorum = (
        yorum.str.lower()
        .str.replace(r"<.*?>|http\S+|www\S+", " ", regex=True)
        .str.replace(r"[^a-z\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    yorum = yorum.apply(
        lambda x: " ".join([w for w in x.split() if w not in stop_words])
    )

    yorum = yorum.apply(
        lambda x: " ".join(map(kok_bul, x.split()))
    )

    return yorum

# ==================== ANA BAŞLIK ====================

st.markdown("""
<div class="hero">
    <div class="hero-title">Amazon Electronics</div>
    <div class="hero-subtitle">AI Review Intelligence</div>
    <div class="electronics">💻 📱 🎧 📷 ⌚</div>
    <div class="hero-description">
        NATURAL LANGUAGE PROCESSING • MACHINE LEARNING
    </div>
</div>
""", unsafe_allow_html=True)

# ==================== MODEL BİLGİLERİ ====================

col1, col2, col3 = st.columns(3)

col1.metric("📊 Total Dataset", "400,000")
col2.metric("🎯 Model Accuracy", "55.58%")
col3.metric("📈 Macro F1 Score", "55.26%")

st.divider()

# ==================== YORUM GİRİŞİ ====================

st.subheader("💬 Customer Review")

yorum = st.text_area(
    "Enter your review in English",
    placeholder="Describe your experience with an electronic product...",
    height=160
)

# ==================== TAHMİN ====================

if st.button("✨ Analyze Review & Predict Rating", use_container_width=True):

    if not yorum.strip():
        st.warning("Please enter a customer review.")

    else:
        temiz_yorum = temizle(yorum)  # Yorumu temizle

        if not temiz_yorum.iloc[0]:
            st.warning("Please enter a meaningful review.")

        else:
            yorum_vec = tfidf.transform(temiz_yorum)  # TF-IDF dönüşümü

            rating = int(model.predict(yorum_vec)[0])  # Rating tahmini
            olasilik = model.predict_proba(yorum_vec)[0]  # Olasılıklar

            # Duygu sınıfı ve sonuç rengi
            if rating <= 2:
                sentiment = "NEGATIVE REVIEW"
                color = "#ef4444"

            elif rating == 3:
                sentiment = "NEUTRAL REVIEW"
                color = "#eab308"

            else:
                sentiment = "POSITIVE REVIEW"
                color = "#22c55e"

            # Beş yıldızlı gösterim
            stars = (
                f'<span style="color:#ffb340;">{"★" * rating}</span>'
                f'<span style="color:#475569;">{"★" * (5-rating)}</span>'
            )

            st.divider()
            st.subheader("🎯 Prediction Results")

            # Sonuç kartı
            st.markdown(
                f'<div class="result-card" style="border:2px solid {color}; box-shadow:0 0 25px {color}25;">'
                f'<div class="stars">{stars}</div>'
                f'<div class="rating-number">{rating} / 5</div>'
                f'<div style="color:{color}; font-size:24px; font-weight:bold;">{sentiment}</div>'
                f'<div style="color:#cbd5e1; font-size:16px; margin-top:15px;">'
                f'Prediction Probability: {max(olasilik):.2%}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

            # Her rating sınıfının olasılığı
            st.subheader("📊 Rating Probability Distribution")

            for sinif, oran in zip(model.classes_, olasilik):

                bar_color = "#ff9900" if int(sinif) == rating else "#64748b"

                st.markdown(f"""
                <div style="display:flex;
                            justify-content:space-between;
                            color:white;">
                    <span>{int(sinif)} Star</span>
                    <strong>{oran:.2%}</strong>
                </div>

                <div class="probability-track">
                    <div style="width:{oran*100:.4f}%;
                                height:100%;
                                background:{bar_color};
                                border-radius:10px;">
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Temizlenmiş yorum
            with st.expander("🔍 View Preprocessed Review"):
                st.write(temiz_yorum.iloc[0])

            st.caption(
                "Prediction probabilities are model estimates, "
                "not guarantees of accuracy."
            )

# ==================== ALT BİLGİ ====================

st.divider()

st.markdown("""
<div class="footer">
    <strong style="color:#ff9900;">Amazon AI Review Intelligence</strong>
    <br><br>
    Logistic Regression • TF-IDF • NLTK • Streamlit
    <br><br>
    Developed by Önder Coşkun
    <br>
    Data Science & Artificial Intelligence Portfolio
</div>
""", unsafe_allow_html=True)
