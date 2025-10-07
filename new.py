import json
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import streamlit as st


file_path = 'merged_summaries.json'
with open(file_path, 'r',encoding="utf-8") as f:
    data = json.load(f)
# print(data)

embedder = SentenceTransformer("./all-MiniLM-L6-v2")
print("✅ Model downloaded")
texts = [item["summary"] for item in data]

embeddings = embedder.encode(texts, convert_to_numpy=True)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

id_to_metadata = {
    i: {
        "pdf_file": data[i]["pdf_file"],
        # "page_number": data[i]["page_number"],
        "summary": data[i]["summary"]
    }
    for i in range(len(data))
}

def search(query, k=2):
    query_vec = embedder.encode([query], convert_to_numpy=True)
    D, I = index.search(query_vec, k)
    results = [id_to_metadata[idx] for idx in I[0] if idx != -1]
    return results

st.set_page_config(page_title="CHATBOT", page_icon='screenshot (2).png')
st.title("CHATBOT", anchor="str")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display past messages
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="🤖" if message["role"]=="assistant" else "👨‍💻"):
        st.markdown(message["content"])

# Handle user input
if prompt := st.chat_input("send a message"):
    # Store user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👨‍💻"):
        st.markdown(prompt)

    # Retrieve from FAISS
    retrieved_docs = search(prompt, k=4)
    # print(retrieved_docs[0])
    # Format response
    if retrieved_docs:
        # response_text = "🔍 Search Results:\n\n" + "\n\n".join([f"- {doc}" for doc in retrieved_docs])
        doc = retrieved_docs[0]
        response_text = f"🔍 Search Results:\n\nPDF File:-\n {doc['pdf_file']}\n\n{doc['summary']}"
    else:
        response_text = "❌ No relevant results found."

    # Show assistant response
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(response_text)

    # Save assistant response
    st.session_state.messages.append({"role": "assistant", "content": response_text})