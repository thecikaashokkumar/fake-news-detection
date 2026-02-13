import streamlit as st
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("📰 Fake News Detection App")

input_text = st.text_area("Enter News Text Here")

if st.button("Predict"):
    vectorized_text = vectorizer.transform([input_text])
    prediction = model.predict(vectorized_text)

    if prediction[0] == 1:
        st.success("This is Real News ✅")
    else:
        st.error("This is Fake News ❌")
