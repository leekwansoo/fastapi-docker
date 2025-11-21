import streamlit as st
import requests
st.title("📄 AI Document Assistant")
question = st.text_input("Ask anything about your document:")
if st.button("Get Answer"):
    response = requests.post(
        "http://127.0.0.1:8000/ask-doc",
        params={"question": question}
    )
    st.write("**Answer:**", response.json()["answer"])