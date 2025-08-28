# 💬 AskCOVID-19 Chatbot

## Overview
**AskCOVID-19** is a Streamlit-based chatbot that answers questions related to COVID-19 data in Malaysia.  
It uses PDF documents as a knowledge source, extracts tables and text, and leverages embeddings with a language model for context-aware responses.  
Users can ask questions or click suggested queries to receive answers along with supporting document snippets.

---

## Test Questions
Example questions used to test the Q&A bot:

- What was the total number of confirmed COVID-19 cases as of 27 November 2022?  
- What was the positivity rate in FT Putrajaya over the last 14 days?  
- How many COVID-19 deaths were reported in the past two weeks?  
- What was the cumulative positivity rate for COVID-19 testing since 1 January 2022?  
- Which two states had the highest 14-day positivity rates, and what were the rates?

---

## Screenshots
Here are some screenshots of the app in action:

![Chat Interface 1](images/photo_2025-08-28_08-42-07.jpg)  
![Chat Interface 2](images/photo_2025-08-28_08-42-06.jpg)  
![Chat Interface 3](images/photo_2025-08-28_08-42-05.jpg)  
![Chat Interface 4](images/photo_2025-08-28_08-42-04.jpg)  

---

## Key Features
1. **Interactive Chat Interface**  
   - User-friendly chat bubbles with gradient styling.  
   - Bot responses include supporting document snippets in expandable boxes.

2. **Knowledge Base & Embeddings**  
   - Loads a PDF (e.g., `COVID19_sitrep_MYS_w-46--47.pdf`).  
   - Extracts both text and tables using `PyPDFLoader` and `tabula`.  
   - Splits text into chunks for embedding.  
   - Stores embeddings in a local **Chroma database** for retrieval.

3. **Custom Document Retrieval**  
   - Keyword-boosted retrieval for metrics like deaths or 14-day statistics.  
   - Returns relevant documents and text snippets for transparency.

4. **Large Language Model (LLM) Integration**  
   - Uses **Ollama LLM** for generating concise answers based on retrieved documents.  
   - Applies a structured prompt with strict rules to avoid hallucination or irrelevant metrics.

5. **Session State Management**  
   - Maintains chat history across interactions.  
   - Supports both typed queries and suggested question buttons.

6. **Suggested Questions**  
   - Provides pre-defined questions to guide users, such as:  
     - "How many new cases were reported in the past 14 days?"  
     - "How many COVID-19 deaths were reported in the past two weeks?"  
     - "What is the current COVID-19 ICU utilization rate?"

---

## Installation & Setup

### Prerequisites
- Python 3.8 or higher
- [Ollama](https://ollama.com/) installed on your machine
- Required Ollama models:
  - `llama3.2` (for generating responses)

### Installing Ollama Models
```bash
ollama pull llama3.2
```

### Install Required Packages
```bash
pip install -r requirements.txt
```

### Running the Application
Make sure Ollama is running:
```bash
ollama serve
```

In a new terminal, start the Streamlit app:
```bash
streamlit run covid19_QnAbot.py
```

