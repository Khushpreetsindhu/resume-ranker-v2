import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq
import os
 
# ── page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Resume Ranker v2",
    page_icon="🧠",
    layout="wide"
)
 
# ── load embedding model (cached so it loads only once) ───────────────────────
@st.cache_resource
def load_model():
    # Free, no API key needed. Downloads once (~90MB), then cached.
    return SentenceTransformer("all-MiniLM-L6-v2")
 
model = load_model()
 
# ── helpers ───────────────────────────────────────────────────────────────────
def extract_text_from_pdf(file) -> str:
    """Same as v1 — unchanged."""
    pdf = PdfReader(file)
    text = ""
    for page in pdf.pages:
        text += page.extract_text() or ""
    return text
 
 
def rank_resumes_semantic(job_description: str, resumes: list[str]) -> list[float]:
    """
    v2 upgrade: replace TF-IDF with sentence-transformer embeddings.
    
    Why this is better than TF-IDF:
    - TF-IDF: matches exact words. "ML engineer" ≠ "machine learning developer"
    - Embeddings: understands meaning. Semantically similar text scores high
      even with different wording. This is the same technique used in RAG pipelines.
    """
    # Embed everything in one batch (fast)
    jd_embedding = model.encode([job_description])          # shape: (1, 384)
    resume_embeddings = model.encode(resumes)               # shape: (n, 384)
    
    # Cosine similarity — same formula as v1, but on semantic vectors now
    scores = cosine_similarity(jd_embedding, resume_embeddings).flatten()
    return scores.tolist()
 
 
def get_llm_feedback(job_description: str, resume_text: str, candidate_name: str) -> str:
    """
    New in v2: use Groq's free LLaMA 3 API to generate human-readable feedback.
    
    Groq is free tier: 14,400 requests/day, very fast (200+ tokens/sec).
    Get your free key at: https://console.groq.com
    
    This is prompt engineering in action — structured prompt → structured output.
    """
    api_key = os.environ.get("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", "")
    
    if not api_key:
        return "⚠️ Add GROQ_API_KEY to get AI feedback (see setup instructions below)"
    
    client = Groq(api_key=api_key)
    
    # Truncate resume to avoid token limits (keep first 1500 chars)
    resume_preview = resume_text[:1500]
    
    prompt = f"""You are a technical recruiter reviewing a resume for an AI/software engineering role.
 
JOB DESCRIPTION:
{job_description[:800]}
 
RESUME (excerpt):
{resume_preview}
 
Provide a brief, structured assessment in exactly this format:
**Strengths:** (2-3 bullet points of matching skills/experience)
**Gaps:** (2-3 bullet points of missing requirements)  
**Verdict:** One sentence hire/no-hire recommendation with reason.
 
Be specific, technical, and concise. No fluff."""
 
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",   # Free on Groq. Fast.
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.3           # Low temp = consistent, factual output
    )
    
    return response.choices[0].message.content
 
 
# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🧠 AI Resume Ranker v2")
st.caption(
    "Upgraded from TF-IDF keyword matching → **semantic embeddings** (sentence-transformers) "
    "+ **LLM feedback** (LLaMA 3 via Groq). "
    "Same idea, proper AI stack."
)
 
# Sidebar — setup instructions
with st.sidebar:
    st.header("⚙️ Setup")
    st.markdown("""
    **To enable LLM feedback:**
    1. Go to [console.groq.com](https://console.groq.com) → free account
    2. Create an API key
    3. Add it below (or set `GROQ_API_KEY` env variable)
    """)
    groq_key_input = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
    if groq_key_input:
        os.environ["GROQ_API_KEY"] = groq_key_input
        st.success("Key set ✓")
    
    st.divider()
    st.markdown("""
    **How v2 differs from v1:**
    - v1: TF-IDF (word frequency matching)
    - v2: Sentence embeddings (semantic similarity)
    - v2: LLM generates gap analysis per resume
    - v2: FastAPI backend (see `api.py`)
    """)
 
# Main layout
col1, col2 = st.columns([1, 1])
 
with col1:
    st.header("Job Description")
    job_description = st.text_area(
        "Paste the job description",
        height=200,
        placeholder="e.g. We are looking for an AI engineer with experience in LLMs, RAG pipelines, Python..."
    )
 
with col2:
    st.header("Upload Resumes")
    uploaded_files = st.file_uploader(
        "Upload PDF resumes",
        type=["pdf"],
        accept_multiple_files=True
    )
 
# ── run ranking ───────────────────────────────────────────────────────────────
if uploaded_files and job_description:
    
    with st.spinner("Extracting text from PDFs..."):
        resumes_text = []
        for file in uploaded_files:
            text = extract_text_from_pdf(file)
            resumes_text.append(text)
 
    with st.spinner("Running semantic similarity scoring..."):
        scores = rank_resumes_semantic(job_description, resumes_text)
 
    # Build results dataframe
    results = pd.DataFrame({
        "Resume": [f.name for f in uploaded_files],
        "Semantic Score": [round(s, 4) for s in scores],
        "Match %": [f"{s*100:.1f}%" for s in scores]
    }).sort_values("Semantic Score", ascending=False).reset_index(drop=True)
    results.index += 1  # rank starts at 1
 
    st.header("📊 Rankings")
    st.dataframe(results, use_container_width=True)
 
    # ── LLM feedback per resume ───────────────────────────────────────────────
    st.header("🤖 LLM Feedback per Candidate")
    st.caption("Powered by LLaMA 3 (Groq). Explains *why* each resume ranked the way it did.")
 
    for i, (file, resume_text, score) in enumerate(
        zip(uploaded_files, resumes_text, scores)
    ):
        rank = results[results["Resume"] == file.name].index[0]
        with st.expander(f"#{rank} — {file.name}  |  Match: {score*100:.1f}%"):
            with st.spinner("Getting LLM feedback..."):
                feedback = get_llm_feedback(job_description, resume_text, file.name)
            st.markdown(feedback)
 
elif uploaded_files and not job_description:
    st.warning("Please enter a job description to start ranking.")
elif job_description and not uploaded_files:
    st.info("Upload one or more PDF resumes to rank.")