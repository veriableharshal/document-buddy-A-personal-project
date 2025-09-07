# Doc Buddy API

Doc Buddy API is a FastAPI-based document assistant that uses Google's Gemini AI and vector embeddings to enable intelligent document processing and querying. Features include ChromaDB for document storage, semantic search capabilities, and a Streamlit chat UI. The system processes documents and provides AI-powered answers based on content.

## Features

- 📄 Document Processing & Embedding
- 🔍 Semantic Search
- 🤖 AI-Powered Question Answering
- 💬 Interactive Chat Interface
- 🔒 Secure API Key Management

## Tech Stack

- **Backend Framework:** FastAPI
- **AI Model:** Google Gemini 2.0 Flash Lite
- **Vector Database:** ChromaDB
- **UI:** Streamlit
- **Language:** Python 3.10

## Project Structure

```
doc_buddy_api/
├── main.py                  # FastAPI application entry point
├── requirements.txt         # Project dependencies
├── chat_ui/                # Streamlit chat interface
├── doc_agent/              # Document processing agent
├── routers/                # API route handlers
├── utils/                  # Utility functions and helpers
└── uploads/                # Document upload directory
```

## Getting Started

### Prerequisites

- Python 3.10
- Google Gemini API Key

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/doc_buddy_api.git
cd doc_buddy_api
```

2. Create a Conda environment:
```bash
conda create -n doc_buddy_env python=3.10
conda activate doc_buddy_env
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```
4. Set up environment variables:
- Create a `.env` file inside the `utils/secret/` directory
- Add your Google Gemini API key:
```
GEMINI_API_KEY=your_api_key_here
```

### Running the Application

1. Start the FastAPI server:
```bash
python main.py
```

2. Launch the Streamlit UI:
```bash
cd chat_ui
streamlit run doc_buddy_streamlit_chat_ui.py
```

The API will be available at `http://localhost:8000` and the Streamlit UI at `http://localhost:8501`.
## API Endpoints

- `POST /embedding/embed_document`: Upload and embed documents
- `POST /embedding/query`: Query embedded documents using semantic search
- `GET /documents/list`: List all uploaded documents
- `GET /documents/{document_id}`: Retrieve a specific document by ID
- `DELETE /documents/{document_id}`: Delete a document by ID
- `POST /chat/ask`: Ask questions about documents via AI-powered chat
- `GET /health`: Health check endpoint


## Acknowledgments

- Google Gemini AI for providing the language model
- FastAPI for the excellent API framework
- streamlit for the user interface
- ChromaDB for vector storage capabilities
