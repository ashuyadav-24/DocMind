import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from datetime import datetime
import io
import re
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from xml.sax.saxutils import escape

load_dotenv()

try:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("🔑 GOOGLE_API_KEY not found in environment variables")
        st.stop()
    genai.configure(api_key=api_key)
except Exception as e:
    st.error(f"❌ Error configuring Google AI: {str(e)}")
    st.stop()

@st.cache_resource
def get_embeddings():
    """Get cached embeddings model"""
    return GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")

@st.cache_resource
def get_llm_model():
    """Get cached LLM model"""
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        temperature=0.3
    )

def init_session_state():
    """Initialize session state variables"""
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'generated_content' not in st.session_state:
        st.session_state.generated_content = {}

def get_pdf_text(pdf_docs):
    """Extract text from uploaded PDF files with error handling"""
    text = ""
    try:
        if not pdf_docs:
            st.warning("📄 Please upload at least one PDF file")
            return ""
        
        for pdf in pdf_docs:
            try:
                pdf_reader = PdfReader(pdf)
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text
                    except Exception as e:
                        st.warning(f"⚠️ Could not extract text from page {page_num + 1} of {pdf.name}")
                        continue
            except Exception as e:
                st.error(f"❌ Error reading PDF {pdf.name}: {str(e)}")
                continue
        
        if not text.strip():
            st.error("❌ No text could be extracted from the uploaded PDFs")
            return ""
            
        return text
    except Exception as e:
        st.error(f"❌ Error processing PDFs: {str(e)}")
        return ""

def get_text_chunks(text):
    """Split text into chunks with error handling"""
    try:
        if not text.strip():
            return []
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=10000, 
            chunk_overlap=1000
        )
        chunks = text_splitter.split_text(text)
        
        if not chunks:
            st.error("❌ Could not create text chunks from the extracted text")
            return []
            
        return chunks
    except Exception as e:
        st.error(f"❌ Error creating text chunks: {str(e)}")
        return []

def get_vector_store(text_chunks):
    """Create and save vector store with error handling"""
    try:
        if not text_chunks:
            st.error("❌ No text chunks available to create vector store")
            return False
        
        embeddings = get_embeddings()
        vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
        vector_store.save_local("faiss_index")
        return True
    except Exception as e:
        st.error(f"❌ Error creating vector store: {str(e)}")
        return False

def get_conversational_chain():
    """Create conversational chain with error handling"""
    try:
        prompt_template = """
        Answer the question as detailed as possible from the provided context. Make sure to provide all the details.
        If the answer is not in the provided context, just say "Answer is not available in the context".
        Do not provide wrong answers.

        Context:
        {context}

        Question: {question}

        Answer:
        """

        model = get_llm_model()
        prompt = PromptTemplate(
            template=prompt_template, 
            input_variables=["context", "question"]
        )
        
        return model, prompt
    except Exception as e:
        st.error(f"❌ Error creating conversational chain: {str(e)}")
        return None, None

def extract_text(content):
    """Convert Gemini/LangChain structured response content into plain text."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                item_text = item.get("text")
                if item_text:
                    parts.append(str(item_text))
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(str(item))
        return "\n".join(parts)

    return str(content)


def create_pdf_bytes(content, title):
    """Create a readable PDF from generated content."""
    content = extract_text(content)
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=title,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "GeneratedTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        spaceAfter=16,
    )
    heading_style = styles["Heading2"]
    body_style = styles["BodyText"]
    body_style.leading = 15

    story = [Paragraph(escape(title), title_style), Spacer(1, 8)]

    for raw_line in content.splitlines():
        line = raw_line.strip()

        if not line:
            story.append(Spacer(1, 7))
            continue

        if line.startswith("#"):
            clean = line.lstrip("#").strip()
            clean = re.sub(r"\*\*(.*?)\*\*", r"\1", clean)
            story.append(Paragraph(escape(clean), heading_style))
            continue

        clean = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
        clean = re.sub(r"__(.*?)__", r"\1", clean)
        clean = clean.replace("`", "")

        if clean.startswith(("- ", "* ", "• ")):
            clean = "• " + clean[2:].strip()

        story.append(Paragraph(escape(clean), body_style))
        story.append(Spacer(1, 4))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def create_pdf_download(content, filename, label, title):
    """Create a PDF download button."""
    st.download_button(
        label=label,
        data=create_pdf_bytes(content, title),
        file_name=filename,
        mime="application/pdf",
    )


def summarize_pdf():
    """Generate PDF summary"""
    try:
        if not os.path.exists("faiss_index"):
            st.error("📄 Please upload and process PDF files first")
            return
        
        with st.spinner("📝 Generating summary..."):
            embeddings = get_embeddings()
            new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
            
            docs = new_db.similarity_search("summary main points key information", k=10)
            
            if not docs:
                st.warning("⚠️ No content found for summarization")
                return
            
            model, _ = get_conversational_chain()
            if not model:
                return
            
            context = "\n\n".join([doc.page_content for doc in docs])
            summary_prompt = f"""
            Please provide a comprehensive summary of the following document content. 
            Include the main points, key findings, and important information:

            {context}

            Summary:
            """
            
            response = model.invoke(summary_prompt)
            
            if response and hasattr(response, 'content'):
                # Convert Gemini structured response into normal text
                summary_text = extract_text(response.content)

                st.success("✅ Summary generated!")
                #st.markdown("### 📋 Document Summary")

                # Display formatted summary instead of JSON
                #st.markdown(summary_text)

                st.info("💡 Scroll down to download your summary")

                # Store plain text instead of Gemini list
                st.session_state.generated_content['summary'] = summary_text
            else:
                st.error("❌ Could not generate summary")
                
    except Exception as e:
        st.error(f"❌ Error generating summary: {str(e)}")

def generate_questions():
    """Generate questions from PDF content"""
    try:
        if not os.path.exists("faiss_index"):
            st.error("📄 Please upload and process PDF files first")
            return
        
        with st.spinner("❓ Generating questions..."):
            embeddings = get_embeddings()
            new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
            
            docs = new_db.similarity_search("main topics concepts important information", k=8)
            
            if not docs:
                st.warning("⚠️ No content found for question generation")
                return
            
            model, _ = get_conversational_chain()
            if not model:
                return
            
            context = "\n\n".join([doc.page_content for doc in docs])
            questions_prompt = f"""
            Based on the following document content, generate 8-10 thoughtful questions that would help someone understand the key concepts and important information. 
            Make the questions clear and specific:

            {context}

            Questions:
            """
            
            response = model.invoke(questions_prompt)
            
            if response and hasattr(response, 'content'):
                st.success("✅ Questions generated!")
                #st.markdown("### ❓ Practice Questions")
                
                questions_text = extract_text(response.content)
                #questions = questions_text.split('\n')
                #questions = [q.strip() for q in questions if q.strip() and ('?' in q or q.strip().endswith('.'))]
                
                #for i, question in enumerate(questions[:10], 1):
                   # question = question.lstrip('0123456789.- ')
                   # st.markdown(f"**{i}.** {question}")
                    
                    #if st.button(f"Get Answer", key=f"answer_{i}"):
                 #       answer_question(question)
                
                #st.info("💡 Scroll down to download your questions")
                st.session_state.generated_content['questions'] = questions_text
            else:
                st.error("❌ Could not generate questions")
                
                
    except Exception as e:
        st.error(f"❌ Error generating questions: {str(e)}")

def generate_mcqs():
    """Generate multiple choice questions"""
    try:
        if not os.path.exists("faiss_index"):
            st.error("📄 Please upload and process PDF files first")
            return
        
        with st.spinner("📝 Generating MCQs..."):
            embeddings = get_embeddings()
            new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
            
            docs = new_db.similarity_search("key concepts important facts definitions", k=6)
            
            if not docs:
                st.warning("⚠️ No content found for MCQ generation")
                return
            
            model, _ = get_conversational_chain()
            if not model:
                return
            
            context = "\n\n".join([doc.page_content for doc in docs])
            mcq_prompt = f"""
            Based on the following document content, create 5 multiple choice questions with 4 options each (A, B, C, D). 
            Include the correct answer at the end. Format each question clearly:

            {context}

            MCQs:
            """
            
            response = model.invoke(mcq_prompt)
            
            if response and hasattr(response, 'content'):
                st.success("✅ MCQs generated!")
                #st.markdown("### 📝 Multiple Choice Questions")
                mcq_text = extract_text(response.content)
                #st.markdown(mcq_text)
                #st.info("💡 Scroll down to download your MCQs")
                
                st.session_state.generated_content['mcqs'] = mcq_text
            else:
                st.error("❌ Could not generate MCQs")
                
    except Exception as e:
        st.error(f"❌ Error generating MCQs: {str(e)}")

def generate_notes():
    """Generate short notes from PDF"""
    try:
        if not os.path.exists("faiss_index"):
            st.error("📄 Please upload and process PDF files first")
            return
        
        with st.spinner("📚 Generating notes..."):
            embeddings = get_embeddings()
            new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
            
            docs = new_db.similarity_search("main concepts key points important information", k=8)
            
            if not docs:
                st.warning("⚠️ No content found for notes generation")
                return
            
            model, _ = get_conversational_chain()
            if not model:
                return
            
            context = "\n\n".join([doc.page_content for doc in docs])
            notes_prompt = f"""
            Create concise, well-organized study notes from the following content. 
            Use bullet points, headings, and clear structure. Focus on key concepts and important information:

            {context}

            Study Notes:
            """
            
            response = model.invoke(notes_prompt)
            
            if response and hasattr(response, 'content'):
                st.success("✅ Notes generated!")
                #st.markdown("### 📚 Study Notes")
                notes_text = extract_text(response.content)
                #st.markdown(notes_text)
                #st.info("💡 Scroll down to download your notes")
                
                st.session_state.generated_content['notes'] = notes_text
            else:
                st.error("❌ Could not generate notes")
                
    except Exception as e:
        st.error(f"❌ Error generating notes: {str(e)}")

def answer_question(question):
    """Answer a specific question"""
    try:
        if not os.path.exists("faiss_index"):
            st.error("📄 Please upload and process PDF files first")
            return
        
        with st.spinner("🔍 Finding answer..."):
            embeddings = get_embeddings()
            new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
            docs = new_db.similarity_search(question)
            
            if not docs:
                st.warning("⚠️ No relevant information found")
                return
            
            model, prompt = get_conversational_chain()
            if not model or not prompt:
                return
            
            context = "\n\n".join([doc.page_content for doc in docs])
            formatted_prompt = prompt.format(context=context, question=question)
            
            response = model.invoke(formatted_prompt)
            
            if response and hasattr(response, 'content'):
                st.success("✅ Answer found!")
                st.write("**Answer:**")
                answer_text = extract_text(response.content)
                st.markdown(answer_text)
            else:
                st.error("❌ Could not generate answer")
                
    except Exception as e:
        st.error(f"❌ Error answering question: {str(e)}")

def user_input(user_question):
    """Process user question and generate response with error handling"""
    try:
        if not user_question.strip():
            st.warning("⚠️ Please enter a question")
            return
        
        if not os.path.exists("faiss_index"):
            st.error("📄 Please upload and process PDF files first")
            return
        
        with st.spinner("🔍 Searching for answer..."):
            embeddings = get_embeddings()
            
            try:
                new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
            except Exception as e:
                st.error("❌ Error loading vector store. Please reprocess your PDFs.")
                return
            
            docs = new_db.similarity_search(user_question)
            
            if not docs:
                st.warning("⚠️ No relevant information found in the uploaded documents")
                return
            
            model, prompt = get_conversational_chain()
            if not model or not prompt:
                return
            
            context = "\n\n".join([doc.page_content for doc in docs])
            formatted_prompt = prompt.format(context=context, question=user_question)
            
            try:
                response = model.invoke(formatted_prompt)
                
                if response and hasattr(response, 'content'):
                    st.success("✅ Answer found!")
                    st.write("**Reply:**")
                    answer_text = extract_text(response.content)
                    st.markdown(answer_text)
                    
                    st.session_state.chat_history.append({
                        'question': user_question,
                        'answer': answer_text,
                        'timestamp': datetime.now()
                    })
                else:
                    st.error("❌ Could not generate a response")
            except Exception as e:
                st.error(f"❌ Error generating response: {str(e)}")
                
    except Exception as e:
        st.error(f"❌ Error processing question: {str(e)}")

def main():
    """Main application function"""
    st.set_page_config(
        page_title="DocMind AI | Chat With Your PDFs",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    init_session_state()
    
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 15% 0%, #1b1033 0%, #0e0b1a 45%, #0a0a12 100%);
    }

    .hero {
        text-align: center;
        padding: 2.6rem 1.5rem 2.2rem 1.5rem;
        border-radius: 20px;
        margin-bottom: 1.8rem;
        background: linear-gradient(135deg, #ff6a3d 0%, #a63dff 55%, #3d6bff 100%);
        box-shadow: 0 15px 40px rgba(120, 60, 255, 0.35);
    }
    .main-header {
        font-family: 'Space Grotesk', sans-serif;
        color: #ffffff;
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
        letter-spacing: -1px;
        text-shadow: 0 2px 12px rgba(0,0,0,0.2);
    }
    .sub-header {
        color: #FFF6EF;
        font-size: 1.2rem;
        margin-bottom: 0.5rem;
        font-weight: 500;
    }
    .tagline {
        color: #FFE8D6;
        font-style: italic;
        font-size: 0.95rem;
        opacity: 0.9;
    }
    .sidebar-header {
        font-family: 'Space Grotesk', sans-serif;
        color: #F3EEFF !important;
        font-size: 1.35rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1330 0%, #12101f 100%);
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    .stButton > button {
        background: linear-gradient(135deg, #ff6a3d 0%, #a63dff 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1rem;
        font-weight: 600;
        transition: all 0.2s ease;
        box-shadow: 0 4px 14px rgba(166, 61, 255, 0.25);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(166, 61, 255, 0.45);
    }
    .info-box {
        background: rgba(255,255,255,0.04);
        color: #EDEAF7;
        padding: 1.1rem 1rem;
        border-radius: 14px;
        margin: 0.4rem 0;
        border: 1px solid rgba(255,255,255,0.09);
        border-top: 3px solid #a63dff;
        height: 100%;
        backdrop-filter: blur(6px);
    }
    .info-box b {
        color: #ffffff;
    }
    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        color: #F3EEFF;
        font-weight: 600;
        font-size: 1.4rem;
        margin: 0.5rem 0 1rem 0;
    }
    .chat-message {
        background: rgba(255,255,255,0.04);
        color: #EDEAF7;
        padding: 0.9rem 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 3px solid #ff6a3d;
    }
    hr {
        border-color: rgba(255,255,255,0.08) !important;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="hero">
        <div class="main-header">DocMind AI</div>
        <div class="sub-header">Chat With Your PDFs Using AI</div>
        <div class="tagline">Perfect for Students • Researchers • Professionals</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<div class="info-box">📚 <b>Study Smarter</b><br>Generate summaries and notes</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="info-box">🔍 <b>Research Faster</b><br>Ask questions instantly</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="info-box">📝 <b>Practice Better</b><br>Generate questions & MCQs</div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="info-box">⚡ <b>Save Time</b><br>Extract key information quickly</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown('<div class="section-title">🚀 AI-Powered Features</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("📋 Summarize PDF", use_container_width=True):
            summarize_pdf()
    
    with col2:
        if st.button("❓ Generate Questions", use_container_width=True):
            generate_questions()
    
    with col3:
        if st.button("📝 Create MCQs", use_container_width=True):
            generate_mcqs()
    
    with col4:
        if st.button("📚 Generate Notes", use_container_width=True):
            generate_notes()
    
    st.markdown("---")
    
    st.markdown('<div class="section-title">💬 Ask Questions About Your PDFs</div>', unsafe_allow_html=True)
    user_question = st.text_input(
        "Enter your question:",
        placeholder="What are the main findings in this research paper?",
        help="Ask any question about your uploaded documents"
    )
    
    if user_question:
        user_input(user_question)
    
    if st.session_state.chat_history:
        with st.expander("📜 Chat History", expanded=False):
            for i, chat in enumerate(reversed(st.session_state.chat_history[-5:])):
                st.markdown(f'<div class="chat-message"><b>Q:</b> {chat["question"]}<br><b>A:</b> {chat["answer"][:200]}...</div>', unsafe_allow_html=True)
    
    if st.session_state.generated_content:
        st.markdown("---")
        st.markdown('<div class="section-title">📥 Download Generated Content</div>', unsafe_allow_html=True)

        cols = st.columns(4)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if 'summary' in st.session_state.generated_content:
            with cols[0]:
                create_pdf_download(
                    st.session_state.generated_content['summary'],
                    f"summary_{timestamp}.pdf",
                    "📋 Download Summary PDF",
                    "Document Summary",
                )

        if 'questions' in st.session_state.generated_content:
            with cols[1]:
                create_pdf_download(
                    st.session_state.generated_content['questions'],
                    f"questions_{timestamp}.pdf",
                    "❓ Download Questions PDF",
                    "Practice Questions",
                )

        if 'mcqs' in st.session_state.generated_content:
            with cols[2]:
                create_pdf_download(
                    st.session_state.generated_content['mcqs'],
                    f"mcqs_{timestamp}.pdf",
                    "📝 Download MCQs PDF",
                    "Multiple Choice Questions",
                )

        if 'notes' in st.session_state.generated_content:
            with cols[3]:
                create_pdf_download(
                    st.session_state.generated_content['notes'],
                    f"notes_{timestamp}.pdf",
                    "📚 Download Notes PDF",
                    "Study Notes",
                )

    with st.sidebar:
        st.markdown('<h2 class="sidebar-header">📁 Document Upload</h2>', unsafe_allow_html=True)
        
        st.markdown("**Quick Start Guide:**")
        st.markdown("1. 📤 Upload your PDF files")
        st.markdown("2. ⚙️ Click 'Process Documents'")
        st.markdown("3. 🚀 Use AI features or ask questions")
        
        st.markdown("---")
        
        pdf_docs = st.file_uploader(
            "Choose PDF files",
            accept_multiple_files=True,
            type=['pdf'],
            help="Upload one or more PDF files to analyze"
        )
        
        if pdf_docs:
            st.success(f"✅ Uploaded {len(pdf_docs)} file(s)")
            for pdf in pdf_docs:
                st.write(f"📄 {pdf.name}")
        
        if st.button("⚙️ Process Documents", type="primary", use_container_width=True):
            if not pdf_docs:
                st.error("❌ Please upload at least one PDF file")
            else:
                with st.spinner("⚙️ Processing documents..."):
                    progress_bar = st.progress(0)
                    
                    progress_bar.progress(25)
                    raw_text = get_pdf_text(pdf_docs)
                    
                    if raw_text:
                        progress_bar.progress(50)
                        text_chunks = get_text_chunks(raw_text)
                        
                        if text_chunks:
                            progress_bar.progress(75)
                            success = get_vector_store(text_chunks)
                            
                            progress_bar.progress(100)
                            
                            if success:
                                st.success("✅ Documents processed successfully!")
                                st.balloons()
                            else:
                                st.error("❌ Failed to process documents")
                        else:
                            st.error("❌ Failed to create text chunks")
                    else:
                        st.error("❌ Failed to extract text from PDFs")
                    
                    progress_bar.empty()
        
        st.markdown("---")
        
        st.markdown("**🤖 AI Model:** Google Gemini 3.5 Flash")
        st.markdown("**🔒 Privacy:** Your documents are processed securely and locally")
        st.markdown("**💡 Tip:** Upload research papers, textbooks, or any PDF documents to get started!")
        
        st.markdown("---")
        
        st.markdown("**Developed by Ashutosh**")

if __name__ == "__main__":
    main()
