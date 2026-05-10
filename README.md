---
title: PDF RAG Agent
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.33.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# 📚 PDF Conversational Agent
## Talk to Your Documents

A simple web application that lets you upload a PDF and ask questions about it. The system reads your document, understands what you're asking, and answers based **only** on what's in the PDF.

---

## 🎯 What It Does

Upload any PDF → Ask questions → Get answers from your document (no hallucinations, no made-up information)

---

## ✨ Features

- **Upload & Chat**: Drop a PDF, wait for processing, start asking questions
- **Smart Answers**: Answers come straight from your document
- **Source Citations**: Every answer shows which page it came from
- **Multi-turn Conversations**: Ask follow-up questions, system remembers context
- **Works Worldwide**: Supports documents in many languages
- **Modern UI**: Clean, easy-to-use web interface

---

## 🔄 How It Works

```
1. You upload a PDF
   ↓
2. System reads and chunks the text
   ↓
3. Text is converted to embeddings (vector form)
   ↓
4. Embeddings are indexed in a database
   ↓
5. You ask a question
   ↓
6. System finds relevant sections
   ↓
7. AI generates answer using those sections
   ↓
8. Answer appears with source info
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Google Gemini API key (free)
- Redis connection string

### Setup

1. **Clone & Enter Directory**
   ```bash
   cd PDF-Constrained-Conversational-Agent
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   source venv/bin/activate  # Mac/Linux
   ```

3. **Install Requirements**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set Up Environment (.env file)**
   ```bash
   # Copy template
   cp .env.example .env
   
   # Edit .env with your keys:
   GEMINI_API_KEY=your-api-key
   REDIS_URL=your-redis-url
   ```

5. **Run It**
   ```bash
   python app.py
   ```

6. **Open Browser**
   ```
   http://localhost:7860
   ```

---

## 📝 Usage

1. Click **"📑 Select PDF"** and choose a PDF file
2. Wait for the **"✅ Processing complete"** message
3. Type your question in the chat box
4. Press Enter to get your answer
5. Ask follow-up questions anytime
6. Click **"🔄 Clear Conversation"** to start fresh

---

## 🏗️ What's Inside

```
core/              → Document processing pipeline
├── parser.py      → Extract text from PDFs
├── chunker.py     → Break text into chunks
├── embedder.py    → Convert text to vectors (FAISS)
├── bm25_retriever.py → Keyword search
├── hybrid_retriever.py → Combine both search methods
├── reranker.py    → Rank best results
└── tools.py       → Extra capabilities for AI

agent/             → AI and memory
├── generator.py   → AI response generation
└── memory.py      → Store conversations

app.py             → The web interface
config.py          → Settings and API keys
```

---

## 🛠️ Technologies

| What | Which |
|------|-------|
| AI Model | Google Gemini 2.5-Flash |
| Embeddings | Gemini Embedding 2 |
| Vector DB | FAISS |
| Search | BM25 + Semantic |
| Web UI | Gradio |
| Storage | Redis |
| Language | Python 3.11 |

---

## ⚙️ Configuration

Edit `config.py` to change:
- `CHUNK_SIZE` → How big each text piece is
- `TOP_K_RETRIEVAL` → How many sections to search
- Model names and thresholds

---

## 🧪 Testing

```bash
pytest tests/
```

---

## 🔒 Security

- API keys stored in `.env` (never in code)
- `.env` is in `.gitignore` (never committed)
- Each browser session is isolated
- No data is logged or stored publicly

---

## 📱 Example Questions

**For a research paper:**
- "What's the main result?"
- "How was the experiment done?"

**For a contract:**
- "What's the payment amount?"
- "Who are the parties?"

**For any document:**
- "Summarize this"
- "What does it say about X?"
- "List all dates mentioned"

---

## 💡 How It Stays Accurate

- ✅ AI only sees what's in your PDF
- ✅ Can't make things up
- ✅ Shows which page each answer comes from
- ✅ If the answer isn't in the PDF, it says so

---

## 📋 What This Project Does

✅ Lets you upload PDFs  
✅ Indexes them smartly  
✅ Answers questions about them  
✅ Prevents AI hallucinations  
✅ Works in multiple languages  
✅ Remembers conversation context  

---

## 👤 Author

**Sachith Reddy** - sachithreddy212@gmail.com

---

## 📄 License

MIT - Free to use and modify

---

**Happy document chatting!** 🚀
