import os
import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate

# Load API key
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("⚠️ Google API key not found. Add it to your `.env` file.")
    st.stop()

st.set_page_config(page_title="Document Genie", layout="wide")
st.markdown("""
# 🧞 Document Genie  

Hi there! I’m your **Document Genie** 👋  
Upload PDFs to answer document-specific questions, or ask anything in general — I’ve got you covered!
""")

# --- Initialize session state ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "faiss_available" not in st.session_state:
    st.session_state.faiss_available = False

# --- PDF Processing ---
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted
    return text

def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
    return splitter.split_text(text)

def build_vector_store(text_chunks):
    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=GOOGLE_API_KEY
        )
        vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
        vector_store.save_local("faiss_index")
        st.session_state.faiss_available = True
        st.success("✅ PDFs processed successfully! You can now ask document-specific questions.")
    except Exception as e:
        st.warning("⚠️ Embedding quota exceeded or error occurred. PDF-based search will not work.")
        st.session_state.faiss_available = False
        st.error(str(e))

# --- QA Chain ---
def get_conversational_chain():
    prompt_template = """
Use the context below to answer the question.
If the answer isn’t in the context, say:
"Sorry, I couldn’t find that in the document."

Context:
{context}

Question:
{question}

Answer:
"""
    model = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.3,
        google_api_key=GOOGLE_API_KEY
    )
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    return load_qa_chain(model, chain_type="stuff", prompt=prompt)

# --- Answer question ---
def answer_user_question(user_question):
    # If FAISS exists and available
    if st.session_state.faiss_available and os.path.exists("faiss_index"):
        try:
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)
            vector_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
            docs = vector_db.similarity_search(user_question)
            chain = get_conversational_chain()
            response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
            answer = response["output_text"]
            source = "📄 From your documents"
        except Exception:
            # Fall back if embedding fails
            model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3, google_api_key=GOOGLE_API_KEY)
            answer = model.predict(user_question)
            source = "💡 General knowledge (fallback)"
    else:
        # No FAISS available → general AI answer
        model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3, google_api_key=GOOGLE_API_KEY)
        answer = model.predict(user_question)
        source = "💡 General knowledge"

    # Save to chat history
    st.session_state.chat_history.append((user_question, answer, source))

# --- Streamlit App ---
def main():
    st.header("💬 Ask Me Anything")

    # Sidebar for PDF upload
    with st.sidebar:
        st.subheader("📂 Upload PDFs (optional)")
        pdf_docs = st.file_uploader("Upload one or more PDFs", accept_multiple_files=True)
        if st.button("🚀 Process PDFs"):
            if not pdf_docs:
                st.warning("⚠️ Upload at least one PDF to process.")
            else:
                with st.spinner("📖 Reading and processing your PDFs..."):
                    raw_text = get_pdf_text(pdf_docs)
                    chunks = get_text_chunks(raw_text)
                    build_vector_store(chunks)

    # User question input
    user_question = st.text_input("💭 Ask your question here:")
    if user_question:
        answer_user_question(user_question)

    # Display chat history
    if st.session_state.chat_history:
        st.markdown("### 🗨️ Chat History")
        for q, a, src in st.session_state.chat_history:
            st.markdown(f"**Q:** {q}")
            st.markdown(f"**A ({src}):** {a}")
            st.markdown("---")

if __name__ == "__main__":
    main()
