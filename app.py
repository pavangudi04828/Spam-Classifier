import streamlit as st
from spam_classifier import train_model, preprocess

# train model once
model, vectorizer = train_model()

st.title("Spam Message Classifier 🚀")

# user input
msg = st.text_input("Enter a message")

# prediction
if st.button("Predict"):
    cleaned_msg = preprocess(msg)

    msg_vector = vectorizer.transform([cleaned_msg])
    result = model.predict(msg_vector)

    if result[0] == 1:
        st.error("SPAM 🚨")
    else:
        st.success("NOT SPAM ✅")