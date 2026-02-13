import streamlit as st
import pickle
st.markdown("""
    <style>
    body {
        background-color: #0E1117;
        color: white;
    }
    .stTextArea textarea {
        font-size: 18px;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)


# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.markdown("<h1 style='text-align: center; color: #4CAF50;'>📰 Fake News Detection App</h1>", unsafe_allow_html=True)


input_text = st.text_area("Enter News Text Here")

if st.button("Predict"):
    vectorized_text = vectorizer.transform([input_text])
    prediction = model.predict(vectorized_text)

    if prediction[0] == 1:
        st.success("This is Real News ✅")
    else:
        st.error("This is Fake News ❌")
