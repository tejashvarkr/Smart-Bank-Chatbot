import os
import subprocess
import streamlit as st
import pdfplumber
import pinecone
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from tempfile import NamedTemporaryFile
from pinecone import Pinecone

# 🔹 Auto-Install Missing Dependencies
required_packages = [
    "streamlit", "pdfplumber",
    "sentence-transformers", "google-generativeai", "pinecone"
]

for package in required_packages:
    try:
        __import__(package)
    except ImportError:
        subprocess.run(["pip", "install", package])

# 🔹 API Keys
PINECONE_API_KEY = "pcsk_2xYkvX_LvTJcEVv23nwWQPULF5tLK84yfn2KoA27yUcCTZnQqDJJXkGu39eNeZieAJKC1w"
GEMINI_API_KEY = "AIzaSyATOkicaIKVnsFmBDzFIiAH3agraUzWXbQ"

# 🔹 Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY, environment="us-east1")
index_name = "bank"
index = pc.Index(index_name)

# 🔹 Load Embedding Model & AI Model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-2.0-flash")
# 🔹 Streamlit UI
st.title("💬 AI-Powered Smart Bank Chatbot")
st.sidebar.header("📂 Upload PDFs (Optional)")

# 🔹 File Upload with Option to Skip
uploaded_files = st.sidebar.file_uploader("Upload PDFs (optional)", accept_multiple_files=True, type=["pdf"])

# 🔹 Function to split text into chunks
def chunk_text(text, chunk_size=80):
    sentences = text.split('. ')
    chunks, current_chunk = [], []

    for sentence in sentences:
        current_chunk.append(sentence)
        if sum(len(s.split()) for s in current_chunk) >= chunk_size:
            chunks.append(". ".join(current_chunk) + ".")
            current_chunk = []

    if current_chunk:
        chunks.append(". ".join(current_chunk) + ".")
    
    return chunks

# 🔹 Function to process PDFs
def ingest_pdf(file):
    with NamedTemporaryFile(delete=False) as temp_pdf:
        temp_pdf.write(file.read())
        temp_pdf_path = temp_pdf.name
    
    with pdfplumber.open(temp_pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                chunks = chunk_text(text, chunk_size=80)
                for j, chunk in enumerate(chunks):
                    if chunk.strip():
                        vector = embedding_model.encode(chunk).tolist()
                        index.upsert([(f"{file.name}_page_{i}_chunk_{j}", vector, {"text": chunk})])
    os.remove(temp_pdf_path)
    st.sidebar.success(f"✅ {file.name} processed!")

# 🔹 Process PDFs only if uploaded
if uploaded_files:
    if st.sidebar.button("Confirm Upload & Process PDFs"):
        for pdf in uploaded_files:
            ingest_pdf(pdf)
        st.sidebar.success("✅ PDFs processed successfully!")
else:
    st.sidebar.info("ℹ️ No PDFs uploaded. You can still ask questions based on existing data.")

# 🔹 Chatbot Function - Uses Gemini for a Structured Response
def chat_with_bot(query):
    greetings = ["hi", "hello", "hey", "hola", "howdy"]
    if query.lower().strip() in greetings:
        return "Hello! How can I assist you today?"  # Simple greeting response

    query_vector = embedding_model.encode(query).tolist()
    result = index.query(vector=query_vector, top_k=3, include_metadata=True)

    if result["matches"]:
        retrieved_texts = [match["metadata"]["text"] for match in result["matches"]]
        combined_text = "\n\n".join(retrieved_texts)

        # structured_prompt = f"""
        # You are an AI assistant. Based on the following retrieved text, provide a structured response.

        # 📌 **User's Query:** {query}

        # 📖 **Retrieved Information:**
        # {combined_text}

        # 🔹 **Structured Response:** Summarize the relevant information.
        # """
        structured_prompt = f"""
You are an AI assistant for a banking chatbot. Answer only meaningful questions related to banking, finance, or user queries. 
If a user says something generic like '{query}', respond naturally without unnecessary details.

📌 **User's Query:** {query}

📖 **Retrieved Information:**
{combined_text}

🔹 **Your Response Should Include:**
1️⃣ A direct and concise answer to the user's question.
2️⃣ Only relevant information without extra details.
3️⃣ A professional and clear explanation.

💡 If the retrieved information is not helpful, respond with: "I'm sorry, but I couldn't find relevant information for your query."
"""

        
        response = model.generate_content(structured_prompt)
        return response.text
    else:
        return model.generate_content(query).text

# 🔹 Chat Interface with History
st.subheader("🏦 Chat with your Bank Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_query = st.chat_input("Ask a question...")
if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = chat_with_bot(user_query)
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
