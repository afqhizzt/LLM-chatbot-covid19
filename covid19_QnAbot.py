import streamlit as st
import os
import pandas as pd
import tabula
import re
import time

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema import Document

# ======= 1. PAGE SETUP & CSS =======
st.set_page_config(page_title="AskCOVID-19", page_icon="💬", layout="wide")

st.markdown("""
    <style>
    .user-bubble {
        background: linear-gradient(145deg, #D8F0B0 0%, #E6F5C8 100%);  /* green gradient inside pink bubble */
        color: black;
        padding: 10px 15px;
        border-radius: 15px;
        margin: 5px;
        max-width: 80%;
        float: right;
        clear: both;
    }
    .bot-bubble {
        background: linear-gradient(145deg, #FFE4EB 0%, #FFD6E0 100%);  /* softer pastel pink gradient */
        color: black;
        padding: 10px 15px;
        border-radius: 15px;
        margin: 5px;
        max-width: 80%;
        float: left;
        clear: both;
    }
    .support-box {
        background-color: #F9F9F9;
        color: #333;
        font-size: 13px;
        padding: 8px 12px;
        border-left: 3px solid #bbb;
        margin: 5px 0;
        border-radius: 10px;
    }
    .stApp {
        background: linear-gradient(135deg, #E6F5C8 0%, #FFD6E0 100%);  /* brighter green to pink gradient */
    }
    </style>
""", unsafe_allow_html=True)

st.title("💬 AskCOVID-19")
st.markdown(
    "<p style='font-size:16px; margin-top: -10px;'>Ask me anything related to COVID-19. I will assist you! 🦠</p>",
    unsafe_allow_html=True
)

# ======= 2. EMBEDDINGS & DB SETUP =======
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PERSIST_DIRECTORY = os.path.join(BASE_DIR, "chroma_db", "chroma_store")

faq_file_path = os.path.join(BASE_DIR, "document", "COVID19_sitrep_MYS_w-46--47.pdf")

if os.path.exists(PERSIST_DIRECTORY) and len(os.listdir(PERSIST_DIRECTORY)) > 0:
    with st.spinner("Loading existing Chroma database..."):
        db = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
else:
    with st.spinner("Creating new Chroma database..."):
        loader = PyPDFLoader(faq_file_path)
        pages = loader.load()

        # Extract tables
        try:
            tables = tabula.read_pdf(faq_file_path, pages="all", multiple_tables=True)
            table_docs = []
            for i, t in enumerate(tables):
                for _, row in t.iterrows():
                    row_text = " | ".join([f"{col}: {row[col]}" for col in t.columns if pd.notna(row[col])])
                    table_docs.append(Document(page_content=f"Table {i+1} Row: {row_text}"))
        except Exception as e:
            st.warning(f"⚠️ Could not extract tables: {e}")
            table_docs = []

        # Combine text + tables
        all_docs = pages + table_docs

        # Split
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=50,
            separators=["\n•", "\n- ", "\n\n", ". "]
        )
        chunks = text_splitter.split_documents(all_docs)

        # Store the extracted docs in Chroma
        db = Chroma.from_documents(chunks, embeddings, persist_directory=PERSIST_DIRECTORY)
        st.success(f"✅ PDF text + tables embedded into Chroma! Total chunks: {len(chunks)}")

# ======= 3. CUSTOM RETRIEVER =======
def custom_retrieve(query: str, db, k: int = 15):
    norm_query = query.lower()
    retriever = db.as_retriever(search_type="mmr", search_kwargs={"k": k})
    results = retriever.invoke(norm_query)

    # Keyword boosting
    keywords = ["death", "deaths", "past two weeks", "14 days"]
    if any(kw in norm_query for kw in keywords):
        all_docs = db.get()
        extra_hits = [
            Document(page_content=doc, metadata={})
            for doc in all_docs["documents"]
            if any(kw in doc.lower() for kw in keywords)
        ]
        results.extend(extra_hits)

    seen, final = set(), []
    for r in results:
        if r.page_content not in seen:
            final.append(r)
            seen.add(r.page_content)

    return final[:k]

# ======= 4. EXTRACT DOCUMENT SNIPPET =======
def extract_relevant_snippets(query: str, docs):
    query_terms = query.lower().split()
    snippets = []

    for doc in docs:
        sentences = re.split(r'(?<=[.!?]) +', doc.page_content)
        for sent in sentences:
            if any(term in sent.lower() for term in query_terms):
                snippets.append(sent.strip())

    return list(dict.fromkeys(snippets))[:5]

# ======= 5. LLM =======
model = Ollama(model="llama3.2")
parser = StrOutputParser()

prompt = ChatPromptTemplate.from_template(
    """
    You are a helpful assistant for answering questions using retrieved documents.

    Rules:
    1. Only use the retrieved documents to answer.  
    2. If the information is present (even if phrased slightly differently), give a direct and concise answer.  
    3. Do not say "I don’t have information" if the answer can be inferred from the retrieved text.  
    4. If truly absent, reply only: "I don't have information about that."  
    5. Never include both "I don't have information..." and an answer in the same response. Choose one.  
    6. If the retrieved documents contain information for a metric that is similar but not exactly what is asked (e.g., incidence vs positivity), clarify the distinction and provide the best matching answer.  
    7. When the question asks for rankings or "top N" (e.g., highest two states), always identify and list them explicitly with their values.  
    8. Do not confuse or substitute metrics. If the question is about positivity rates, only report positivity rates (not incidence, hospital beds, etc.).  
    9. When reporting deaths, always extract the number of deaths explicitly (not just percentages or case fatality rates).

    Question: {query}
    Retrieved Docs: {docs}

    Final Answer:
    """
)

chain = prompt | model | parser

# ======= 6. SESSION STATE =======
if "history" not in st.session_state:
    st.session_state.history = []

# ======= 7. CHAT DISPLAY =======
for msg in st.session_state.get("history", []):
    if msg["role"] == "user":
        st.markdown(f"<div class='user-bubble'>{msg['content']}</div>", unsafe_allow_html=True)
    elif msg["role"] == "bot":
        st.markdown(f"<div class='bot-bubble'>{msg['content']}</div>", unsafe_allow_html=True)
        if msg.get("docs"):
            with st.expander("📄 Supporting Document"):
                for s in msg["docs"]:
                    st.markdown(f"<div class='support-box'>- {s}</div>", unsafe_allow_html=True)

# ======= 8. SUGGESTED QUESTIONS =======
suggested_questions = [
    "How many new cases were reported in the past 14 days?",
    "How many COVID-19 deaths were reported in the past two weeks?",
    "What is the current COVID-19 intensive care unit (ICU) utilization rate?"
]

st.markdown(
    "<p style='font-size:18px; font-weight:bold;'>💡 Suggested Questions</p>",
    unsafe_allow_html=True
)
cols = st.columns(len(suggested_questions))
for i, question in enumerate(suggested_questions):
    if cols[i].button(question):
        st.session_state.clicked_question = question

# ======= 9. INPUT =======
query = st.chat_input("Ask a question...")

# Determine the actual query: typed or clicked
if hasattr(st.session_state, "clicked_question"):
    query_to_process = st.session_state.clicked_question
    del st.session_state.clicked_question  
elif query:
    query_to_process = query
else:
    query_to_process = None

if query_to_process:
    # 1. Add user message immediately to history
    st.session_state.history.append({"role": "user", "content": query_to_process})

    # 2️. Display user message right away
    st.markdown(f"<div class='user-bubble'>{query_to_process}</div>", unsafe_allow_html=True)

    # 3️. Generate bot response
    with st.spinner("Thinking..."):
        docs = custom_retrieve(query_to_process, db, k=20)
        docs_text = "\n\n".join([doc.page_content for doc in docs])
        response = chain.invoke({"docs": docs_text, "query": query_to_process})
        snippets = extract_relevant_snippets(query_to_process, docs)

    # 4️. Typing animation & show supporting docs 
    bot_placeholder = st.empty()
    bot_text = ""
    for char in response:
        bot_text += char
        bot_placeholder.markdown(f"<div class='bot-bubble'>{bot_text}</div>", unsafe_allow_html=True)
        time.sleep(0.01)

    if snippets:
        with st.expander("📄 Supporting Document"):
            for s in snippets:
                st.markdown(f"<div class='support-box'>- {s}</div>", unsafe_allow_html=True)

    # 5️. Append bot message to session state (so future reruns keep it)
    st.session_state.history.append({"role": "bot", "content": response, "docs": snippets})
