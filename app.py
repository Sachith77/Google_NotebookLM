"""
app.py — The Main Application and UI
====================================

This is the entry point for the PDF-Constrained Conversational Agent.
It wires together all the backend modules into a Gradio web interface.

Key responsibilities:
1. Provide a UI for uploading PDFs and chatting.
2. Orchestrate the Ingestion Pipeline (Upload -> Parse -> Chunk -> Index).
3. Orchestrate the Generation Pipeline (Query -> Retrieve -> Rerank -> LLM -> UI).
4. Manage session state (linking the browser tab to a Redis memory session).
"""

import os
import uuid
import time
from typing import Dict, List, Tuple

import gradio as gr

from core.parser import PDFParser
from core.chunker import TextChunker
from core.embedder import FAISSEmbedder
from core.bm25_retriever import BM25Retriever
from core.hybrid_retriever import HybridRetriever
from config import INDEX_DIR
from core.reranker import CrossEncoderReranker
from agent.memory import SessionMemory
from agent.generator import LLMGenerator
from core.query_router import QueryRouter
from core.factual_answerer import FactualAnswerer
from core.metadata_store import DocumentMetadata
from core.tools import ToolExecutor
from collections import Counter
from utils.logger import get_logger

log = get_logger(__name__)


# =====================================================================
# UI Transform Helpers
# =====================================================================

def transform_thinking_tags(text: str) -> str:
    """
    Converts raw <thinking>...</thinking> tags in streamed LLM output into
    a Gradio-renderable HTML <details> accordion. This allows the user to
    watch the agent's reasoning stream live and collapse it afterwards.

    Safe for partial/streaming text: if a tag is only partially received
    (e.g. the stream ends mid-tag like "<thinki" or "</thinking"),
    the function returns the text unchanged to prevent broken HTML.
    """
    # Guard: closing tag partially streamed — check ALL partial prefixes
    # (e.g. "</thinki", "</thinking", etc.) before any replacement runs.
    _CLOSING = "</thinking>"
    if any(_CLOSING[:i] in text for i in range(2, len(_CLOSING))) and _CLOSING not in text:
        return text
    # Guard: opening tag partially streamed (e.g. "<thinki" or "<thinking" without ">")
    if "<thinking" in text and "<thinking>" not in text:
        return text
    text = text.replace(
        "<thinking>",
        "<details open>\n<summary>Agent Thinking...</summary>\n\n"
    )
    text = text.replace("</thinking>", "\n</details>\n\n")
    return text


def strip_thinking(text: str) -> str:
    """
    Strips <thinking>...</thinking> blocks from the final LLM response
    before saving to Redis conversation memory. This prevents the model
    from seeing its own reasoning in future turns, which bloats the
    context window and can confuse subsequent responses.
    """
    import re
    return re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL).strip()

# =====================================================================
# Global Backend Components (Initialised once on startup)
# =====================================================================

log.info("Starting up backend components...")
embedder = FAISSEmbedder()
bm25 = BM25Retriever()
hybrid_retriever = HybridRetriever(embedder=embedder, bm25=bm25)
reranker = CrossEncoderReranker()
generator = LLMGenerator()

# Prepare persistence paths
os.makedirs(INDEX_DIR, exist_ok=True)
FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
FAISS_MAP_PATH = os.path.join(INDEX_DIR, "faiss_map.pkl")
BM25_INDEX_PATH = os.path.join(INDEX_DIR, "bm25.pkl")

# Attempt to load existing indices
if embedder.load_index(FAISS_INDEX_PATH, FAISS_MAP_PATH):
    log.info("Persistent FAISS index loaded successfully.")
    
if bm25.load_index(BM25_INDEX_PATH):
    log.info("Persistent BM25 index loaded successfully.")

log.info("All backend components initialised successfully.")


# =====================================================================
# Pipeline Functions
# =====================================================================

def process_pdf(pdf_filepath: str, session_id: str) -> str:
    """
    The Ingestion Pipeline.
    Runs when a user uploads a file.
    """
    if not pdf_filepath:
        return "Please upload a PDF file first."
        
    try:
        log.info(f"Processing uploaded PDF: {pdf_filepath}")
        
        # 1. Parse (extract text, filter headers)
        with open(pdf_filepath, "rb") as f:
            raw_bytes = f.read()
        parser = PDFParser(raw_bytes)
        clean_pages, page_boundaries = parser.parse()
        
        # Calculate Metadata
        total_chars = sum(len(text) for _, text in clean_pages)
        words = []
        for _, text in clean_pages:
            words.extend(text.lower().split())
        word_count = len(words)
        word_frequencies = dict(Counter(words))
        page_count = parser.num_pages
        full_text = " ".join([text for _, text in clean_pages])
        
        metadata = DocumentMetadata(page_count, word_count, total_chars, word_frequencies, page_boundaries, full_text)
        SessionMemory(session_id).save_metadata(metadata)
        
        # 2. Chunk
        chunker = TextChunker(clean_pages)
        chunks = chunker.chunk()
        
        if not chunks:
            return "Failed to extract any text chunks from the PDF. It may be empty or an image-only PDF."
            
        # 3. Index (Build FAISS and BM25)
        start_time = time.time()
        embedder.build_index(chunks)
        bm25.build_index(chunks)
        
        # 4. Persist indices to disk
        embedder.save_index(FAISS_INDEX_PATH, FAISS_MAP_PATH)
        bm25.save_index(BM25_INDEX_PATH)
        
        end_time = time.time()
        
        msg = f"[SUCCESS] PDF processed successfully!\n- Extracted {len(chunks)} chunks.\n- Indexed in {end_time - start_time:.2f} seconds.\n\nYou can now ask questions."
        log.info(msg.replace("\n", " "))
        return msg
        
    except Exception as e:
        err_msg = f"[ERROR] Error processing PDF: {str(e)}"
        log.error(err_msg)
        return err_msg


def chat_inference(user_message, chat_history, session_id):
    """
    The Generation Pipeline.
    Runs every time the user sends a message.
    
    Gradio expects a generator that yields the full updated chat_history
    so it can stream the response to the UI.
    """
    # Initialize memory for this specific user session
    memory = SessionMemory(session_id)

    # GUARD: Check that a PDF has actually been uploaded and indexed.
    # If the user sends a message with no PDF loaded, embedder.index is None.
    # Without this check, the pipeline would run on an empty FAISS index,
    # get zero results, and the LLM might answer from general world knowledge —
    # breaking our core "PDF-constrained" guarantee.
    if embedder.index is None or embedder.index.ntotal == 0:
        chat_history.append({"role": "assistant", "content": "⚠️ System: Please upload and process a PDF document first before asking questions."})
        yield chat_history
        return
    
    # 1. Update UI immediately with the user's message and a blank assistant response
    chat_history.append({"role": "user", "content": user_message})
    chat_history.append({"role": "assistant", "content": ""})
    yield chat_history
    
    # 2. Retrieve Conversation Context from Redis
    recent_history = memory.get_history()
    
    # Retrieve Metadata
    metadata = memory.get_metadata()
    if not metadata:
        chat_history.append({"role": "assistant", "content": "⚠️ System: Document metadata not found. Please re-upload the PDF to initialize the semantic engine."})
        yield chat_history
        return
        
    # 3. Route Query
    router = QueryRouter()
    routing_result = router.classify(user_message)
    intent = routing_result["intent"]
    sub_intent = routing_result.get("sub_intent")
    
    verified_fact = None
    if intent == "factual":
        answerer = FactualAnswerer(metadata)
        verified_fact = answerer.answer(sub_intent, user_message)
        log.info(f"Query routed as FACTUAL. Fact: {verified_fact}")
        best_chunks = []
    elif intent == "aggregation":
        log.info("Query routed as AGGREGATION. Falling back to hybrid retrieval due to pipeline limitations.")
        candidate_chunks = hybrid_retriever.retrieve(user_message)
        best_chunks = reranker.rerank(user_message, candidate_chunks)
    else:
        log.info("Query routed as SEMANTIC.")
        candidate_chunks = hybrid_retriever.retrieve(user_message)
        best_chunks = reranker.rerank(user_message, candidate_chunks)
    
    # 5. Generation Stage (LLM)
    tool_executor = ToolExecutor(metadata)
    partial_response = ""
    # We pass the question, the retrieved context, and the short-term memory
    response_stream = generator.generate_with_tools(
        query=user_message,
        chunks=best_chunks,
        history=recent_history,
        tool_executor=tool_executor,
        verified_fact=verified_fact
    )

    first_chunk_received = False

    # Expected on-screen sequence for a tool-using query:
    # Step 1: User sends message
    # Step 2: "🔧 Running tool: ..." appears (existing tool status)
    # Step 3: Tool status is REPLACED (not appended) by empty string before final answer
    # Step 4: 🧠 Agent Thinking accordion appears, expanded, streaming reasoning
    # Step 5: </thinking> closes the accordion section
    # Step 6: Final answer text streams below the accordion
    # Step 7: Stream ends — user can click to collapse the accordion
    for chunk in response_stream:
        if isinstance(chunk, dict) and chunk.get("type") == "tool_status":
            chat_history[-1]["content"] = f"Running tool: {chunk['name']}..."
            yield chat_history
        else:
            if not first_chunk_received:
                chat_history[-1]["content"] = ""  # Explicitly clear "Running tool" preamble
                first_chunk_received = True

            partial_response += chunk
            # Only transform a display copy — keep partial_response raw for memory storage
            chat_history[-1]["content"] = transform_thinking_tags(partial_response)
            yield chat_history

    # 6. Save Turn to Memory (Post-Generation)
    # Strip <thinking> blocks before persisting so the LLM does not see its
    # own reasoning in future turns (reduces context bloat and confusion).
    memory.save_turn(user_message, strip_thinking(partial_response))


# =====================================================================
# Gradio UI Layout — Modernized & Professional
# =====================================================================

def create_modern_theme():
    """Create a dark theme with bright neon accents."""
    return gr.themes.Soft(
        primary_hue="cyan",
        secondary_hue="purple",
    ).set(
        body_background_fill="#0f172a",
        block_background_fill="#1a2844",
        block_border_color="#00d4ff",
        input_background_fill="#1f3a5f",
        input_border_color="#00d4ff",
        button_primary_background_fill="#00d4ff",
        button_primary_text_color="#0f172a",
        button_primary_border_color="#00d4ff",
        block_title_text_color="#00d4ff",
        block_info_text_color="#a8dadc",
    )

with gr.Blocks(title="PDF-Constrained Agent") as demo:
    # Hidden state for Session ID
    session_id_state = gr.State(lambda: str(uuid.uuid4()))
    
    # ─── HEADER SECTION ───
    with gr.Row(elem_classes="header-container"):
        gr.Markdown("""
        # 📚 PDF AI Agent
        ##### Chat with Your Documents
        """, elem_classes="header-text")
    
    # ─── MAIN CONTENT ───
    with gr.Row(elem_classes="main-container"):
        # LEFT SIDEBAR: Upload & Controls
        with gr.Column(scale=1, min_width=300, elem_classes="sidebar-container"):
            gr.Markdown("## 🚀 Controls", elem_classes="section-title")
            
            with gr.Group(elem_classes="upload-group"):
                pdf_input = gr.File(
                    label="📑 Upload PDF",
                    file_types=[".pdf"],
                    file_count="single",
                    elem_classes="file-input"
                )
                
                status_output = gr.Markdown(
                    value="⏳ **Ready for PDF**",
                    elem_classes="status-box"
                )
            
            gr.Markdown("---", elem_classes="divider")
            
            gr.Markdown("## ⚡ Quick Actions", elem_classes="section-title")
            with gr.Group(elem_classes="actions-group"):
                clear_btn = gr.Button(
                    "🔄 Clear Chat",
                    size="lg",
                    elem_classes="clear-btn"
                )
            
            gr.Markdown("""
            ### 💡 Tips
            • Upload a PDF first
            • Ask specific questions  
            • All answers from your doc
            • Check source citations
            """, elem_classes="tips-box")
        
        # RIGHT PANEL: Chat Interface
        with gr.Column(scale=3, elem_classes="chat-container"):
            gr.Markdown("## 💬 Conversation", elem_classes="section-title")
            
            with gr.Group(elem_classes="chat-group"):
                # Chat interface
                chatbot = gr.Chatbot(
                    label="Chat History",
                    height=650,
                    show_label=False,
                    elem_classes="chatbot"
                )
                
                msg_input = gr.Textbox(
                    label="",
                    placeholder="💭 Ask me about the document... (press Enter to send)",
                    lines=1,
                    interactive=True,
                    show_label=False,
                    elem_classes="msg-input"
                )
                # Send button for desktop/mobile and JS fallback for Enter key
                send_btn = gr.Button("Send", elem_id="send-btn", elem_classes="send-btn")
                # Small script to ensure Enter key triggers the Send button when input focused
                gr.HTML('<script>document.addEventListener("keydown", function(e){const el=document.querySelector(".msg-input textarea, .msg-input input"); if(!el) return; if(document.activeElement===el && e.key==="Enter"){ e.preventDefault(); const b=document.getElementById("send-btn"); if(b) b.click(); }});</script>')
    
    # ─── EVENT HANDLERS ───
    
    # PDF Upload Handler
    def handle_pdf_upload(pdf_file, session_id):
        result = process_pdf(pdf_file, session_id)
        if "[SUCCESS]" in result:
            return f"✅ **PDF Ready!**\n\n{result.replace('[SUCCESS] ', '')}"
        else:
            return f"❌ **Error**\n\n{result.replace('[ERROR] ', '')}"
    
    pdf_input.upload(
        fn=handle_pdf_upload,
        inputs=[pdf_input, session_id_state],
        outputs=[status_output]
    )
    
    # Chat Submit Handler
    msg_input.submit(
        fn=chat_inference,
        inputs=[msg_input, chatbot, session_id_state],
        outputs=[chatbot]
    ).then(
        fn=lambda: "",
        inputs=None,
        outputs=[msg_input]
    )
    # Bind Send button to same handler as Enter/submit
    send_btn.click(
        fn=chat_inference,
        inputs=[msg_input, chatbot, session_id_state],
        outputs=[chatbot]
    ).then(
        fn=lambda: "",
        inputs=None,
        outputs=[msg_input]
    )
    
    # Clear Conversation Handler
    def clear_memory(session_id):
        SessionMemory(session_id).clear()
        return [], ""
    
    clear_btn.click(
        fn=clear_memory,
        inputs=[session_id_state],
        outputs=[chatbot, msg_input]
    )


# Standard Python execution guard
if __name__ == "__main__":
    log.info("Starting Gradio server...")
    # launch() starts the local web server.
    # share=False keeps it local. Set True to generate a public link.
    
    custom_css = """
    /* ──────────────────── GLOBAL STYLES ──────────────────── */
    :root {
        --bg-dark: #0f172a;
        --bg-darker: #0a0e27;
        --bg-panel: #1a2844;
        --accent-cyan: #00d4ff;
        --accent-purple: #a855f7;
        --accent-pink: #ec4899;
        --text-light: #e0e7ff;
        --text-muted: #a8dadc;
    }
    
    body {
        background: linear-gradient(135deg, #0f172a 0%, #1a1a3e 50%, #0f172a 100%);
        color: var(--text-light);
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* ──────────────────── HEADER ──────────────────── */
    .header-container {
        background: transparent;
        border: none;
        border-radius: 12px;
        padding: 1.5rem 1rem;
        margin: 1rem 0.5rem;
    }

    .header-text h1 {
        color: var(--text-light);
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
    }

    .header-text h5 {
        color: var(--text-muted);
        font-size: 0.95rem;
        font-weight: 400;
        margin-top: 0.25rem;
        letter-spacing: 0.6px;
    }
    
    /* ──────────────────── MAIN CONTAINER ──────────────────── */
    .main-container {
        gap: 2rem;
        padding: 1rem;
    }
    
    /* ──────────────────── SIDEBAR ──────────────────── */
    .sidebar-container {
        background: linear-gradient(180deg, rgba(26,36,58,0.6), rgba(20,30,50,0.6));
        border: 1px solid rgba(255,255,255,0.03);
        border-radius: 10px;
        padding: 1.25rem;
    }
    
    .section-title {
        color: var(--accent-cyan);
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 1rem;
        text-shadow: 0 0 10px rgba(0, 212, 255, 0.3);
    }
    
    .upload-group {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.05) 0%, rgba(168, 85, 247, 0.05) 100%);
        border: 2px dashed var(--accent-cyan);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: inset 0 0 10px rgba(0, 212, 255, 0.1);
    }
    
    .file-input {
        border-color: var(--accent-cyan) !important;
    }
    
    .status-box {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(168, 85, 247, 0.1) 100%);
        border-left: 4px solid var(--accent-cyan);
        border-radius: 8px;
        padding: 1rem;
        margin-top: 1rem;
        color: var(--accent-cyan);
        font-weight: 600;
    }
    
    .divider {
        opacity: 0.3;
        margin: 1.5rem 0;
    }
    
    .actions-group {
        background: rgba(26, 40, 68, 0.5);
        border: 1px solid var(--accent-purple);
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1.5rem;
    }
    
    .clear-btn {
        background: linear-gradient(135deg, var(--accent-purple) 0%, var(--accent-pink) 100%) !important;
        border: none !important;
        color: white !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
        padding: 0.75rem 1.5rem !important;
        box-shadow: 0 0 15px rgba(168, 85, 247, 0.4) !important;
        transition: all 0.3s ease !important;
    }
    
    .clear-btn:hover {
        transform: translateY(-2px);
        box-shadow: 0 0 25px rgba(168, 85, 247, 0.6) !important;
    }
    
    .tips-box {
        background: linear-gradient(135deg, rgba(168, 85, 247, 0.1) 0%, rgba(236, 72, 153, 0.1) 100%);
        border: 1px solid var(--accent-purple);
        border-radius: 8px;
        padding: 1rem;
        color: var(--text-muted);
        font-size: 0.9rem;
        line-height: 1.6;
    }
    
    /* ──────────────────── CHAT CONTAINER ──────────────────── */
    .chat-container {
        background: linear-gradient(180deg, rgba(10,16,30,0.6), rgba(12,18,34,0.6));
        border: 1px solid rgba(255,255,255,0.03);
        border-radius: 10px;
        padding: 1.25rem;
    }
    
    .chat-group {
        background: rgba(8,12,22,0.55);
        border-radius: 8px;
        overflow: hidden;
    }
    
    .chatbot {
        background: transparent;
        border: none !important;
    }
    
    .msg-input {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(168, 85, 247, 0.1) 100%) !important;
        border: 2px solid var(--accent-cyan) !important;
        color: var(--text-light) !important;
        border-radius: 10px !important;
        padding: 1rem !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
    }
    
    .msg-input:focus {
        border-color: var(--accent-purple) !important;
        box-shadow: 0 0 15px rgba(168, 85, 247, 0.3) !important;
    }

    /* Message bubbles */
    .chatbot .message {
        color: var(--text-light) !important;
        background: rgba(255,255,255,0.02) !important;
        padding: 0.6rem 0.9rem !important;
        border-radius: 10px !important;
        margin: 0.4rem 0 !important;
        max-width: 80% !important;
    }

    .chatbot .message.user {
        background: linear-gradient(90deg, rgba(0,212,255,0.12), rgba(168,85,247,0.12)) !important;
        color: #c9f7ff !important;
        align-self: flex-end !important;
    }

    .chatbot .message.assistant {
        background: rgba(255,255,255,0.03) !important;
        color: var(--text-light) !important;
        align-self: flex-start !important;
    }
    
    /* ──────────────────── SCROLLBAR ──────────────────── */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(0, 212, 255, 0.05);
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, var(--accent-cyan) 0%, var(--accent-purple) 100%);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, var(--accent-purple) 0%, var(--accent-pink) 100%);
    }

    /* Send button */
    .send-btn {
        background: linear-gradient(90deg, var(--accent-cyan), var(--accent-purple)) !important;
        color: #071029 !important;
        border-radius: 8px !important;
        padding: 0.6rem 1rem !important;
        margin-top: 0.5rem !important;
        font-weight: 700 !important;
        box-shadow: 0 6px 18px rgba(0,212,255,0.12) !important;
    }
    """
    
    demo.launch(server_name="0.0.0.0", share=False, css=custom_css, theme=create_modern_theme())
