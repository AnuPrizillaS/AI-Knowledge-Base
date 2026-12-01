# 📚 AI Knowledge Base – RAG Chatbot

An AI-powered document question-answering application that allows users to upload PDF documents and ask questions about their contents. It uses Retrieval-Augmented Generation (RAG), LangChain, ChromaDB, Hugging Face embeddings and Google Gemini to generate context-aware answers with source references.

## 🚀 Project Overview

The AI Knowledge Base helps users retrieve information from PDF documents without manually searching through every page.

Users can upload PDF files, process their contents and interact with an AI chatbot that retrieves relevant information and generates answers based on the uploaded documents.

## ✨ Features

- **PDF Upload:** Upload multiple PDF documents through the Streamlit interface.
- **PDF Text Extraction:** Extract text and page metadata from uploaded documents.
- **Text Chunking:** Split documents into smaller chunks for efficient retrieval.
- **Text Embeddings:** Convert document chunks into numerical vectors using Hugging Face embeddings.
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **AI-Powered Answers:** Generate answers using Google Gemini.
- **Conversational Memory:** Use recent conversation history to understand follow-up questions.
- **Source Citations:** Display source PDF filenames and page numbers.
- **Grounded Responses:** Instruct the AI to answer using retrieved document context and avoid unsupported claims.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| LangChain | RAG application framework |
| Google Gemini | Large Language Model |
| ChromaDB | Vector database |
| Hugging Face | Text embedding model |
| Sentence Transformers | Embedding generation |
| PyPDF | PDF text extraction |

## 🏗️ Project Structure

```text
AI-Knowledge-Base/
│
├── documents/
│   ├── company_document.pdf
│   ├── research_paper.pdf
│   └── Skill_Nexis_LLM_Development_Week_1.pdf
│
├── app.py
├── ingest.py
├── rag.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

**Note:** The `chroma_db/` folder is generated automatically when documents are processed. It is excluded from GitHub.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/AnuPrizillaS/AI-Knowledge-Base.git
```

### 2. Navigate to the project folder

```bash
cd AI-Knowledge-Base
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure the Gemini API key

Create a `.env` file in the project root directory.

Add your Google Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Get an API key from [Google AI Studio](https://aistudio.google.com/apikey).

**Important:** Never upload your `.env` file or expose your API key publicly.

## ▶️ Running the Application

Start the Streamlit application:

```bash
python -m streamlit run app.py
```

Open the local application in your browser:

```text
http://localhost:8501
```

## 📖 How to Use

1. Open the AI Knowledge Base application.
2. Upload one or more PDF documents.
3. Click **Process Uploaded PDFs**.
4. Wait for document extraction, chunking and embedding generation.
5. Enter a question in the chatbot.
6. Receive an AI-generated answer based on the retrieved document information.
7. View the source filename and page number associated with the retrieved content.
8. Ask follow-up questions using conversational history.

## 🔄 How RAG Works

The application follows this workflow:

1. **Document Upload:** Users upload PDF documents.
2. **Text Extraction:** PDF loaders extract document text and metadata.
3. **Text Splitting:** Extracted text is divided into smaller chunks.
4. **Embedding Generation:** Hugging Face converts chunks into numerical vectors.
5. **Vector Storage:** ChromaDB stores the embeddings and document metadata.
6. **Similarity Search:** The user's question is matched against stored document vectors.
7. **Context Retrieval:** Relevant document chunks are supplied to Gemini.
8. **Answer Generation:** Gemini generates an answer using the retrieved context.
9. **Source Attribution:** The application displays document filenames and page numbers.

## 🔐 Environment and Security

The following files and folders are excluded from GitHub:

- `.env`
- `venv/`
- `chroma_db/`
- `__pycache__/`

Users must configure their own Gemini API key before running the application.

## 🎯 Project Objective

The objective of this project is to develop an AI-powered knowledge retrieval system that makes information stored in PDF documents easier to access through natural-language conversations.

## 👩‍💻 Author

**Anu Prizilla**

GitHub: [AnuPrizillaS](https://github.com/AnuPrizillaS)

## 🚀 Live Application

Try the working application here:

**Live Demo:** https://ai-knowledge-base-9fsyjhdexwvpbalcrrt4q6.streamlit.app/

**GitHub Repository:** https://github.com/AnuPrizillaS/AI-Knowledge-Base

## 📌 Future Enhancements

- Support for additional document formats.
- Improved retrieval accuracy and ranking.
- Advanced document management.
- Enhanced chatbot interface.
- Cloud deployment and public access.
- More advanced conversational capabilities.

---

**Built with Python, LangChain, ChromaDB, Hugging Face and Google Gemini.**