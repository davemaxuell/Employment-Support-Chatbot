# 🤖 Employment Support Chatbot (취업 지원 챗봇)

An AI-powered employment support system that helps job seekers with CV analysis, job matching, and career guidance using advanced RAG (Retrieval-Augmented Generation) technology.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-latest-green.svg)
![React](https://img.shields.io/badge/React-19-61dafb.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## ✨ Features

### 💬 AI Chatbot
- **RAG-based Q&A** - Answers questions using job posting database
- **Web Search Fallback** - Automatically searches the web when RAG confidence is low
- **Thinking Mode** - Deep reasoning for complex queries
- **Light Mode** - Fast responses for simple questions

### 📄 CV Analyzer
- **PDF Parsing** - Extracts content from uploaded CVs using Docling
- **Job Fit Scoring** - Calculates compatibility between CV and job description
- **Skill Gap Analysis** - Identifies missing skills and suggests improvements
- **Learning Resources** - Automatically searches for recommended courses/tutorials

### 🔍 Job Search
- **Skill-based Matching** - Finds relevant job postings based on extracted skills
- **Direct Links** - Provides clickable links to job listings

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| **Backend** | FastAPI, Python 3.10+ |
| **Frontend** | React 19, Vite |
| **LLM** | Ollama (EXAONE 3.5) |
| **Embeddings** | `intfloat/multilingual-e5-large` |
| **Vector DB** | Pinecone |
| **PDF Parsing** | Docling |
| **Web Search** | Tavily |

## 📋 Prerequisites

- Python 3.10+
- Node.js 18+
- [Ollama](https://ollama.ai/) with EXAONE models:
  ```bash
  ollama pull exaone3.5:7.8b
  ollama pull exaone3.5:2.4b
  ollama pull exaone-deep:2.4b
  ```
- Pinecone API key
- Tavily API key (for web search)

## 🚀 Installation

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/Employment-Support-Chatbot.git
cd Employment-Support-Chatbot
```

### 2. Set up Python environment
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

### 3. Configure environment variables
```bash
cp .env.example .env
```

Edit `.env` with your API keys:
```env
PINECONE_API_KEY=your_pinecone_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Optional backend settings:
```env
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
MAX_CV_UPLOAD_MB=10
```

### 4. Set up frontend
```bash
cd frontend/frontend-react
npm install
cd ../..
```

The frontend uses `/api` by default. During local development, Vite proxies `/api` to `http://127.0.0.1:8000`. For a deployed API, copy `frontend/frontend-react/.env.example` to `frontend/frontend-react/.env` and set `VITE_API_BASE_URL`.

### 5. Run the application
```bash
python run_system.py
```

This starts both:
- **Backend**: http://localhost:8000
- **Frontend**: http://localhost:5173

## 📁 Project Structure

```
├── app/
│   ├── rag/                    # RAG system components
│   │   ├── agent_advanced.py   # Main RAG orchestrator
│   │   ├── agent_search.py     # Web search agent
│   │   ├── agent_thinking.py   # Deep reasoning module
│   │   ├── pinecone_retriever.py
│   │   └── config.py           # Configuration
│   ├── cv_agent.py             # CV analysis logic
│   ├── router.py               # FastAPI endpoints
│   └── ollama_client.py        # LLM client
├── frontend/
│   └── frontend-react/         # React UI
├── scripts/                    # Utility scripts
├── main.py                     # FastAPI app entry
├── run_system.py               # Combined startup script
└── requirements.txt
```

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/chat` | Send chat message with RAG |
| POST | `/analyze-cv` | Upload and analyze CV |
| POST | `/search-jobs-by-skills` | Search jobs by skills |
| GET | `/` | Health check |

## 🎯 Usage

### Chat Mode
1. Open the frontend at http://localhost:5173
2. Type your question about jobs or career advice
3. Toggle **Debug Mode** to see retrieved chunks
4. Toggle **Thinking Mode** for complex reasoning

### CV Analysis Mode
1. Switch to CV Analysis mode in sidebar
2. Upload your CV (PDF)
3. Enter target job description
4. Get personalized feedback with improvement suggestions

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [EXAONE](https://github.com/LG-AI-EXAONE) - Korean LLM by LG AI Research
- [Ollama](https://ollama.ai/) - Local LLM runtime
- [Pinecone](https://www.pinecone.io/) - Vector database
- [Docling](https://github.com/DS4SD/docling) - PDF parsing
