
import streamlit as st
import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import rag


# Project folder
BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"

DOCUMENTS_DIR.mkdir(exist_ok=True)


# Page configuration
st.set_page_config(
    page_title="AI Knowledge Base",
    page_icon="📚",
    layout="wide"
)


# Application heading
st.title("📚 AI Knowledge Base")

st.write(
    "Upload PDF documents and ask questions "
    "about their contents using AI."
)


# --------------------------------
# PDF UPLOAD SECTION
# --------------------------------

st.subheader("📁 Upload Your PDF Documents")

uploaded_files = st.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


if uploaded_files:

    st.write("Selected documents:")

    for file in uploaded_files:
        st.write(f"📄 {file.name}")


if st.button("Process Uploaded PDFs"):

    if not uploaded_files:

        st.warning("Please upload at least one PDF.")

    else:

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        successful_files = []

        with st.spinner("Processing your PDF documents..."):

            try:

                for file in uploaded_files:

                    # Save PDF in documents folder
                    file_path = DOCUMENTS_DIR / Path(file.name).name

                    with open(file_path, "wb") as f:
                        f.write(file.getbuffer())

                    # Remove old chunks if this PDF was
                    # previously uploaded under the same path
                    existing = rag.vector_db.get(
                        where={"source": str(file_path)}
                    )

                    if existing["ids"]:
                        rag.vector_db.delete(
                            ids=existing["ids"]
                        )

                    # Extract PDF text
                    loader = PyPDFLoader(str(file_path))
                    pages = loader.load()

                    if not pages:
                        st.warning(
                            f"No readable text found in {file.name}."
                        )
                        continue

                    # Split text into smaller chunks
                    chunks = splitter.split_documents(pages)

                    if not chunks:
                        st.warning(
                            f"No text chunks found in {file.name}."
                        )
                        continue

                    # Generate embeddings and store in ChromaDB
                    rag.vector_db.add_documents(chunks)

                    successful_files.append(file.name)

                if successful_files:

                    st.success(
                        "PDF documents processed successfully!"
                    )

                    for name in successful_files:
                        st.write(f"✅ {name}")

                    st.info(
                        "You can now ask questions about these documents."
                    )

                else:
                    st.warning(
                        "No documents were added. Check that your PDFs "
                        "contain readable text."
                    )

            except Exception as e:

                st.error(f"An error occurred: {e}")


st.divider()


# --------------------------------
# CHATBOT SECTION
# --------------------------------

st.subheader("💬 Ask Questions About Your Documents")


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
question = st.chat_input(
    "Ask something about your documents..."
)


if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)


    with st.chat_message("assistant"):

        with st.spinner("Searching your documents..."):

            try:

                answer, sources = rag.ask_question(
    question,
    chat_history=st.session_state.messages[:-1]
)

                st.markdown(answer)

                # Collect unique sources
                unique_sources = set()

                for doc in sources:

                    source = os.path.basename(
                        doc.metadata.get("source", "Unknown")
                    )

                    page = doc.metadata.get("page", 0) + 1

                    unique_sources.add((source, page))


                # Display citations
                if unique_sources:

                    st.markdown("**📄 Sources:**")

                    for source, page in sorted(unique_sources):
                        st.write(
                            f"- {source} — Page {page}"
                        )

                # Save answer in chat history
                answer_display = answer

                if unique_sources:

                    answer_display += "\n\n**📄 Sources:**\n"

                    for source, page in sorted(unique_sources):
                        answer_display += (
                            f"- {source} — Page {page}\n"
                        )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer_display
                    }
                )

            except Exception as e:

                st.error(f"An error occurred: {e}")
