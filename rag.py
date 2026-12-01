
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

DB_PATH = "chroma_db"


# ==========================================
# 2. GET GEMINI API KEY
# ==========================================

api_key = os.getenv("GEMINI_API_KEY")

# If running on Streamlit Cloud, read from Secrets
if not api_key:
    try:
        import streamlit as st
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = None

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY is missing. "
        "Add it to your .env file or Streamlit Secrets."
    )


# ==========================================
# 3. INITIALIZE EMBEDDING MODEL
# ==========================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# 4. CONNECT TO CHROMADB
# ==========================================

vector_db = Chroma(
    persist_directory=DB_PATH,
    embedding_function=embeddings
)


# ==========================================
# 5. CONNECT TO GEMINI
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key
)


# ==========================================
# 6. HELPER FUNCTION
# ==========================================

def extract_text(response):

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            item["text"]
            for item in content
            if isinstance(item, dict) and "text" in item
        )

    return str(content)


# ==========================================
# 7. CONVERSATIONAL RAG FUNCTION
# ==========================================

def ask_question(question, chat_history=None):

    if chat_history is None:
        chat_history = []

    recent_history = chat_history[-6:]

    history_text = ""

    for message in recent_history:

        role = message.get("role", "user").capitalize()
        content = message.get("content", "")

        history_text += f"\n{role}: {content}\n"

    # --------------------------------------
    # A. UNDERSTAND FOLLOW-UP QUESTIONS
    # --------------------------------------

    search_question = question

    if recent_history:

        rewrite_prompt = f"""
You are a question-rewriting assistant.

Use the conversation history to understand the user's
latest question.

Rewrite the latest question as a standalone question
that can be understood without reading the history.

Rules:
1. Resolve references such as "it", "they", "that",
   "those", and "its" using the conversation history.
2. Keep the original meaning.
3. Do not answer the question.
4. Do not add facts that were not mentioned.
5. If the latest question is already clear, keep it unchanged.
6. Return only the rewritten question.

Conversation History:
{history_text}

Latest Question:
{question}

Standalone Question:
"""

        rewritten_response = llm.invoke(rewrite_prompt)

        search_question = extract_text(
            rewritten_response
        ).strip()

        if not search_question:
            search_question = question

    # --------------------------------------
    # B. RETRIEVE RELEVANT DOCUMENT CHUNKS
    # --------------------------------------

    results = vector_db.similarity_search(
        search_question,
        k=3
    )

    if not results:

        return (
            "I couldn't find relevant information "
            "in the uploaded documents.",
            []
        )

    # --------------------------------------
    # C. BUILD DOCUMENT CONTEXT
    # --------------------------------------

    context = ""

    for doc in results:

        source = os.path.basename(
            doc.metadata.get("source", "Unknown")
        )

        page = doc.metadata.get("page", 0) + 1

        context += (
            f"\nSource: {source}, Page: {page}\n"
            f"{doc.page_content}\n"
        )

    # --------------------------------------
    # D. GENERATE ANSWER USING GEMINI
    # --------------------------------------

    prompt = f"""
You are an AI knowledge assistant.

Answer the user's latest question using ONLY
the information available in the document context.

Instructions:

1. Do not invent or assume facts.
2. If the answer is not available in the documents,
   clearly say that the uploaded documents do not contain it.
3. Explain answers in simple and clear language.
4. Include relevant source filenames and page numbers.
5. Cite only documents that directly support your answer.
6. Use conversation history to understand follow-up questions.
7. Conversation history is for understanding the question.
   It is NOT a source of factual information.
8. Use only the retrieved document context for factual answers.
9. Do not use outside knowledge.

Conversation History:
{history_text}

Document Context:
{context}

User's Latest Question:
{question}

Standalone Search Question:
{search_question}

Answer:
"""

    response = llm.invoke(prompt)

    answer = extract_text(response)

    # --------------------------------------
    # E. RETURN ANSWER AND SOURCES
    # --------------------------------------

    return answer, results


# ==========================================
# 8. TEST THE RAG SYSTEM FROM TERMINAL
# ==========================================

if __name__ == "__main__":

    print("\n" + "=" * 50)
    print("       AI KNOWLEDGE BASE - RAG CHATBOT")
    print("=" * 50)

    chat_history = []

    while True:

        question = input(
            "\nAsk a question (type 'exit' to stop): "
        ).strip()

        if question.lower() in ["exit", "quit"]:
            print("\nThank you for using AI Knowledge Base!")
            break

        if not question:
            print("\nPlease enter a question.")
            continue

        try:

            answer, sources = ask_question(
                question,
                chat_history
            )

            print("\nAI Answer:\n")
            print(answer)

            print("\nRetrieved Sources:\n")

            unique_sources = set()

            for doc in sources:

                source = os.path.basename(
                    doc.metadata.get("source", "Unknown")
                )

                page = doc.metadata.get("page", 0) + 1

                unique_sources.add((source, page))

            for source, page in sorted(unique_sources):
                print(f"- {source}, Page {page}")

            chat_history.append(
                {
                    "role": "user",
                    "content": question
                }
            )

            chat_history.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

            print("\n" + "=" * 50)

        except Exception as e:

            print(f"\nAn error occurred: {e}")
