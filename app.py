
import re
import streamlit as st
import pickle
from pathlib import Path


OTP_TERM_PATTERN = re.compile(
    r"\b(?:otp|one[\s-]?time\s+(?:password|passcode|code)|"
    r"(?:verification|security|login|authentication)\s+code|passcode|pin)\b",
    re.IGNORECASE,
)
OTP_CONTEXT_PATTERN = re.compile(
    r"\b(?:your\s+code|verify|verification|login|sign[\s-]?in|authenticate)\b",
    re.IGNORECASE,
)
OTP_NUMBER_PATTERN = re.compile(r"\b\d{4,8}\b")


def is_otp_message(message):
    if OTP_TERM_PATTERN.search(message):
        return True

    return bool(
        OTP_NUMBER_PATTERN.search(message)
        and OTP_CONTEXT_PATTERN.search(message)
    )


# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="NEXUS AI | Spam Detector",
    page_icon="🛡️",
    layout="wide"
)

folder = Path(__file__).resolve().parent

# ---------------- LOAD AI MODEL ----------------

@st.cache_resource
def load_ai():
    with open(folder / "spam_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open(folder / "vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


try:
    model, vectorizer = load_ai()
except Exception as error:
    st.error(f"Could not load AI model: {error}")
    st.stop()

# ---------------- FUTURISTIC DESIGN ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080510, #140a27, #090514);
    color: white;
}

.block-container {
    max-width: 1100px;
    padding-top: 3rem;
}

h1, h2, h3, p, label {
    color: white !important;
}

.hero {
    text-align: center;
    padding: 35px;
    border: 1px solid #843cff;
    border-radius: 22px;
    background: linear-gradient(120deg, #1c1035, #100b20);
    box-shadow: 0 0 25px #792cff33;
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 52px;
    font-weight: 800;
    background: linear-gradient(90deg, #b47aff, #e5c5ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #c8b6e8 !important;
    font-size: 17px;
}

.metric {
    background: #19102b;
    border: 1px solid #7040a5;
    border-radius: 16px;
    padding: 22px;
    text-align: center;
    margin-bottom: 20px;
}

.metric h3 {
    color: #bd8cff !important;
    font-size: 15px;
}

.metric h2 {
    font-size: 27px;
}

.result {
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    margin-top: 25px;
}

.spam {
    background: #351323;
    border: 1px solid #ff477e;
    box-shadow: 0 0 20px #ff477e33;
}

.genuine {
    background: #102c27;
    border: 1px solid #35d6a0;
    box-shadow: 0 0 20px #35d6a033;
}

.otp {
    background: #211735;
    border: 1px solid #b47aff;
    box-shadow: 0 0 20px #b47aff33;
}

.stTextArea textarea {
    background: #110b1d !important;
    color: white !important;
    border: 1px solid #9855ed !important;
    border-radius: 12px !important;
}

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #792cff, #b14dff);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    border: 1px solid white;
    box-shadow: 0 0 20px #a34dff;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🛡️ NEXUS AI</h1>
    <h2>INTELLIGENT SPAM DETECTION SYSTEM</h2>
    <p>Advanced Machine Learning • Smart Message Analysis</p>
</div>
""", unsafe_allow_html=True)

# ---------------- DASHBOARD ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric">
        <h3>AI ENGINE</h3>
        <h2>🟢 ONLINE</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric">
        <h3>TRAINING DATA</h3>
        <h2>5,572</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric">
        <h3>ML ALGORITHM</h3>
        <h2>LINEAR SVM</h2>
    </div>
    """, unsafe_allow_html=True)

# ---------------- MESSAGE ANALYZER ----------------

st.markdown("## 🔎 Message Analyzer")

st.write(
    "Enter any SMS message below. OTPs are detected separately; other messages "
    "are classified using learned language patterns, not exact dataset matches."
)

with st.form("spam_form"):

    message = st.text_area(
        "ENTER YOUR MESSAGE",
        placeholder="Type or paste your SMS message here...",
        height=160
    )

    analyze = st.form_submit_button("⚡ ANALYZE MESSAGE")

# ---------------- PREDICTION ----------------

if analyze:

    if not message.strip():
        st.warning("Please enter a message first.")

    elif is_otp_message(message):
        st.markdown("""
        <div class="result otp">
            <h1>🔐 OTP MESSAGE DETECTED</h1>
            <h3>Never share a one-time code. Use it only if you requested it.</h3>
        </div>
        """, unsafe_allow_html=True)
        st.caption("Check the sender and ignore unexpected OTP messages.")

    else:
        message_vector = vectorizer.transform([message])

        if message_vector.nnz == 0:
            st.warning(
                "I could not assess this message because it contains no words the model recognizes. "
                "Try entering more of the message."
            )
        else:
            prediction = model.predict(message_vector)[0]

            probabilities = model.predict_proba(message_vector)[0]

            confidence = max(probabilities) * 100

            if prediction == "spam":

                st.markdown(f"""
                <div class="result spam">
                    <h1>🚨 SPAM DETECTED</h1>
                    <h3>This message may be unwanted or suspicious.</h3>
                    <h2>Confidence: {confidence:.2f}%</h2>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown(f"""
                <div class="result genuine">
                    <h1>✅ GENUINE MESSAGE</h1>
                    <h3>This message appears to be legitimate.</h3>
                    <h2>Confidence: {confidence:.2f}%</h2>
                </div>
                """, unsafe_allow_html=True)

            st.caption(
                "AI predictions are not guarantees. Always verify suspicious links and requests."
            )

# ---------------- FOOTER ----------------

st.markdown("""
<br><br>
<hr>
<div style="text-align:center; color:#a78acb;">
    <p>🛡️ NEXUS AI | College Mini Project</p>
    <p>Powered by Machine Learning and Python</p>
</div>
""", unsafe_allow_html=True)
