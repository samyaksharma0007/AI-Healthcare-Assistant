import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load model and vectorizer
model = joblib.load("src/disease_model.pkl")
vectorizer = joblib.load("src/text_vectorizer.pkl")

st.set_page_config(page_title="AI Healthcare Assistant", page_icon="🩺", layout="centered")

st.title("🩺 AI Healthcare Assistant")
st.write("Enter your symptoms below and I’ll predict possible diseases, suggest a doctor, and give you care tips.")

# Doctor recommendation mapping
doctor_map = {
    "Psoriasis": "👨‍⚕️ Dermatologist (Skin Specialist)",
    "Diabetes": "👨‍⚕️ Endocrinologist (Hormone & Metabolism Specialist)",
    "Hypertension": "👨‍⚕️ Cardiologist (Heart Specialist)",
    "Asthma": "👨‍⚕️ Pulmonologist (Lung Specialist)",
    "Arthritis": "👨‍⚕️ Rheumatologist (Joint Specialist)",
    "Depression": "👨‍⚕️ Psychiatrist (Mental Health Specialist)",
}

# Care tips mapping
care_tips = {
    "Psoriasis": [
        "🧴 Keep skin moisturized regularly.",
        "🚿 Take lukewarm showers instead of hot ones.",
        "🥗 Maintain a healthy diet and avoid triggers like alcohol & smoking."
    ],
    "Diabetes": [
        "🥗 Eat a balanced diet with low sugar.",
        "🏃 Exercise regularly to control blood sugar.",
        "💧 Stay hydrated and monitor glucose levels daily."
    ],
    "Hypertension": [
        "🍽️ Reduce salt intake in food.",
        "🧘 Practice relaxation techniques like yoga or meditation.",
        "🚶 Exercise daily and maintain healthy body weight."
    ],
    "Asthma": [
        "😷 Avoid dust, smoke, and allergens.",
        "💊 Always carry your prescribed inhaler.",
        "🏃 Do light exercises to strengthen lungs."
    ],
    "Arthritis": [
        "🏋️ Engage in low-impact exercises like swimming or yoga.",
        "🥦 Maintain a balanced anti-inflammatory diet.",
        "🧊 Use hot/cold packs for pain relief."
    ],
    "Depression": [
        "💬 Talk to trusted friends, family, or a counselor.",
        "🏃 Stay active with regular exercise.",
        "😴 Maintain a proper sleep routine."
    ]
}

# Red alert conditions mapping
red_alert_conditions = {
    "Hypertension": "⚠️ Severe high blood pressure may lead to stroke or heart attack. Seek immediate medical help if you experience chest pain, vision problems, or severe headache.",
    "Asthma": "⚠️ Severe asthma attacks can be life-threatening. If you experience difficulty speaking, blue lips, or extreme shortness of breath, seek emergency care.",
    "Diabetes": "⚠️ Uncontrolled diabetes can lead to organ damage. If you feel confused, faint, or have extremely high/low sugar levels, visit a doctor immediately.",
    "Depression": "⚠️ Severe depression can be dangerous. If you ever feel like harming yourself, please reach out to a mental health helpline immediately."
}

# Input box
user_input = st.text_area("Describe your symptoms:", "")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter your symptoms before predicting.")
    else:
        # Transform input
        X = vectorizer.transform([user_input])

        # Get probabilities for all classes
        probs = model.predict_proba(X)[0]

        # Get top 3 predictions
        top_indices = np.argsort(probs)[::-1][:3]
        top_diseases = [model.classes_[i] for i in top_indices]
        top_probs = [probs[i] for i in top_indices]

        # Display predictions
        st.subheader("🔍 Top Predictions")
        for disease, prob in zip(top_diseases, top_probs):
            st.write(f"**{disease}** — {prob*100:.2f}% confidence")

            # Add doctor recommendation
            st.info(f"👉 Suggested Doctor: {doctor_map.get(disease, 'General Physician')}")

            # Add prevention & care tips
            if disease in care_tips:
                st.subheader(f"🩺 Prevention & Care Tips for {disease}:")
                for tip in care_tips[disease]:
                    st.write(f"- {tip}")

            # Add red alert warning if serious
            if disease in red_alert_conditions:
                st.error(red_alert_conditions[disease])

        # Bar chart
        st.subheader("📊 Prediction Probabilities")
        df = pd.DataFrame({
            "Disease": top_diseases,
            "Probability": [p*100 for p in top_probs]
        })
        st.bar_chart(df.set_index("Disease"))

# Medical Disclaimer Footer
st.markdown(
    """
    ---
    ⚠️ **Disclaimer:**  
    This AI assistant is for **educational purposes only**.  
    It is **not a substitute for professional medical advice, diagnosis, or treatment**.  
    Always consult a qualified doctor for health concerns.
    """,
    unsafe_allow_html=True
)