from flask import Flask, request, jsonify
from flask_cors import CORS
import fitz  # PyMuPDF
import os
from datasets import Dataset
from tqdm import tqdm
from langchain.docstore.document import Document as LangchainDocument
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores.utils import DistanceStrategy
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline, T5Tokenizer, T5ForConditionalGeneration
import torch
from langchain_community.vectorstores import FAISS
import re
import nltk
from collections import Counter
import threading
import time

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass

app = Flask(__name__)
CORS(app)

# Define global variables
KNOWLEDGE_VECTOR_DATABASE = None
READER_LLM = None
SUMMARIZER_PIPELINE = None
MODEL_LOADING_LOCK = threading.Lock()

# Split documents
MARKDOWN_SEPARATORS = ["\n#{1,6}", "\n\\\\*+\n", "\n---+\n", "\n_+\n", "\n\n", "\n", ". ", ""]

def initialize_summarizer():
    """Initialize lightweight summarizer for faster processing"""
    global SUMMARIZER_PIPELINE
    if SUMMARIZER_PIPELINE is None:
        print("Initializing lightweight summarizer...")
        try:
            # Use distilbart for faster summarization
            SUMMARIZER_PIPELINE = pipeline(
                'summarization',
                model='sshleifer/distilbart-cnn-12-6',
                device=-1,  # CPU only
                max_length=150,
                min_length=40,
                truncation=True,
                clean_up_tokenization_spaces=True
            )
            print("Lightweight summarizer initialized successfully.")
        except Exception as e:
            print(f"Error loading distilbart, falling back to t5-small: {e}")
            # Fallback to t5-small
            SUMMARIZER_PIPELINE = pipeline(
                'summarization',
                model='t5-small',
                device=-1,
                max_length=120,
                min_length=30,
                truncation=True
            )

def clean_and_format_text(text):
    """Clean and format extracted text for better processing"""
    if not text:
        return ""
    
    # Remove excessive whitespace and newlines
    text = re.sub(r'\n\s*\n', '\n\n', text)  # Replace multiple newlines with double newline
    text = re.sub(r'[ \t]+', ' ', text)      # Replace multiple spaces/tabs with single space
    text = re.sub(r'\n ', '\n', text)        # Remove spaces at beginning of lines
    
    # Remove page numbers and headers/footers (common patterns)
    text = re.sub(r'\n\d+\n', '\n', text)    # Remove standalone page numbers
    text = re.sub(r'Page \d+', '', text)     # Remove "Page X"
    
    # Fix common OCR issues
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)  # Add space between lowercase and uppercase
    text = re.sub(r'([.!?])([A-Z])', r'\1 \2', text)  # Add space after punctuation
    
    return text.strip()

def identify_paper_sections(text):
    """Identify and extract different sections of a research paper"""
    sections = {}
    
    # Common section patterns
    section_patterns = {
        'title': [
            r'^(.{10,200}?)(?:\n|\s{2,})',  # First meaningful line
            r'(?:^|\n)([A-Z][^.\n]{10,150})(?:\n\n|\n[A-Z])',
        ],
        'abstract': [
            r'(?i)(?:^|\n)\s*(?:abstract|summary)\s*[:\-]?\s*\n(.{100,2000}?)(?=\n\n|\n[A-Z][a-z]|\n\d+\.|\nKeywords|\nIntroduction)',
            r'(?i)(?:^|\n)\s*(?:abstract)\s*[:\-]?\s*(.{100,2000}?)(?=\n\n|\nKeywords|\nIntroduction)',
        ],
        'introduction': [
            r'(?i)(?:^|\n)\s*(?:1\.?\s*)?introduction\s*[:\-]?\s*\n(.{200,3000}?)(?=\n\n[A-Z]|\n\d+\.|\nMethodology|\nMethods|\nRelated Work)',
            r'(?i)(?:^|\n)\s*(?:introduction|background)\s*[:\-]?\s*\n(.{200,2000}?)(?=\n\n|\n[A-Z]|\n\d+\.)',
        ],
        'methodology': [
            r'(?i)(?:^|\n)\s*(?:\d+\.?\s*)?(?:methodology|methods|approach|experimental setup)\s*[:\-]?\s*\n(.{200,3000}?)(?=\n\n[A-Z]|\n\d+\.|\nResults|\nExperiments)',
            r'(?i)(?:^|\n)\s*(?:methods|methodology)\s*[:\-]?\s*\n(.{200,2000}?)(?=\n\n|\n[A-Z]|\n\d+\.)',
        ],
        'results': [
            r'(?i)(?:^|\n)\s*(?:\d+\.?\s*)?(?:results|experiments|evaluation|findings)\s*[:\-]?\s*\n(.{200,3000}?)(?=\n\n[A-Z]|\n\d+\.|\nDiscussion|\nConclusion)',
            r'(?i)(?:^|\n)\s*(?:results|findings)\s*[:\-]?\s*\n(.{200,2000}?)(?=\n\n|\n[A-Z]|\n\d+\.)',
        ],
        'conclusion': [
            r'(?i)(?:^|\n)\s*(?:\d+\.?\s*)?(?:conclusion|discussion|summary|concluding remarks)\s*[:\-]?\s*\n(.{200,2000}?)(?=\n\n[A-Z]|\n\d+\.|\nReferences|\nBibliography|$)',
            r'(?i)(?:^|\n)\s*(?:conclusion|summary)\s*[:\-]?\s*\n(.{200,1500}?)(?=\n\n|\nReferences|$)',
        ],
        'keywords': [
            r'(?i)(?:^|\n)\s*(?:keywords|key words)\s*[:\-]?\s*(.{10,200}?)(?=\n\n|\nIntroduction|\n[A-Z])',
        ]
    }
    
    for section_name, patterns in section_patterns.items():
        for pattern in patterns:
            match = re.search(pattern, text, re.MULTILINE | re.DOTALL)
            if match:
                content = match.group(1).strip()
                if len(content) > 50:  # Ensure meaningful content
                    sections[section_name] = content
                    break
    
    return sections

def extract_key_information(text):
    """Extract key information like authors, publication info, etc."""
    info = {}
    
    # Extract potential authors (names in title area)
    author_patterns = [
        r'(?i)(?:authors?|by)\s*[:\-]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]*\.?)*(?:\s*,\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]*\.?)*)*)',
        r'([A-Z][a-z]+\s+[A-Z][a-z]+(?:\s*,\s*[A-Z][a-z]+\s+[A-Z][a-z]+)*)',
    ]
    
    for pattern in author_patterns:
        match = re.search(pattern, text[:1000])
        if match:
            info['authors'] = match.group(1).strip()
            break
    
    # Extract publication year
    year_match = re.search(r'(?:19|20)\d{2}', text[:2000])
    if year_match:
        info['year'] = year_match.group()
    
    # Extract DOI
    doi_match = re.search(r'(?i)doi\s*[:\-]?\s*(10\.\d+/[^\s]+)', text)
    if doi_match:
        info['doi'] = doi_match.group(1)
    
    return info

def generate_section_summary(section_content, section_name, max_length=200):
    """Generate summary for a specific section"""
    global SUMMARIZER_PIPELINE
    
    if not section_content or len(section_content.strip()) < 100:
        return None
    
    try:
        # Clean the content
        clean_content = re.sub(r'\s+', ' ', section_content).strip()
        
        # Adjust max_length based on section
        if section_name == 'abstract':
            max_length = min(150, len(clean_content) // 3)
        elif section_name == 'methodology':
            max_length = min(180, len(clean_content) // 4)
        elif section_name == 'results':
            max_length = min(200, len(clean_content) // 3)
        else:
            max_length = min(150, len(clean_content) // 4)
        
        min_length = min(40, max_length // 3)
        
        result = SUMMARIZER_PIPELINE(
            clean_content,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True
        )
        
        summary = result[0]['summary_text'].strip()
        
        # Post-process
        if summary and not summary.endswith('.'):
            summary += '.'
        if summary:
            summary = summary[0].upper() + summary[1:]
        
        return summary
        
    except Exception as e:
        print(f"Error summarizing {section_name}: {e}")
        return None

def create_structured_summary(sections, key_info):
    """Create a well-structured research paper summary"""
    summary_parts = []
    
    # Title and basic info
    if 'title' in sections:
        title = sections['title'][:200].strip()
        if not title.endswith('.'):
            title += '.'
        summary_parts.append(f"**TITLE:** {title}")
    
    # Authors and year
    info_line = []
    if 'authors' in key_info:
        info_line.append(f"Authors: {key_info['authors']}")
    if 'year' in key_info:
        info_line.append(f"Year: {key_info['year']}")
    
    if info_line:
        summary_parts.append(f"**PUBLICATION INFO:** {' | '.join(info_line)}")
    
    # Abstract/Overview
    if 'abstract' in sections:
        abstract_summary = generate_section_summary(sections['abstract'], 'abstract')
        if abstract_summary:
            summary_parts.append(f"**ABSTRACT:** {abstract_summary}")
    
    # Keywords
    if 'keywords' in sections:
        keywords = sections['keywords'][:200].strip()
        summary_parts.append(f"**KEYWORDS:** {keywords}")
    
    # Introduction/Background
    if 'introduction' in sections:
        intro_summary = generate_section_summary(sections['introduction'], 'introduction')
        if intro_summary:
            summary_parts.append(f"**INTRODUCTION:** {intro_summary}")
    
    # Methodology
    if 'methodology' in sections:
        method_summary = generate_section_summary(sections['methodology'], 'methodology')
        if method_summary:
            summary_parts.append(f"**METHODOLOGY:** {method_summary}")
    
    # Results
    if 'results' in sections:
        results_summary = generate_section_summary(sections['results'], 'results')
        if results_summary:
            summary_parts.append(f"**RESULTS:** {results_summary}")
    
    # Conclusion
    if 'conclusion' in sections:
        conclusion_summary = generate_section_summary(sections['conclusion'], 'conclusion')
        if conclusion_summary:
            summary_parts.append(f"**CONCLUSION:** {conclusion_summary}")
    
    # If we have very few sections, create a general summary
    if len(summary_parts) < 3:
        general_summary = create_fallback_summary(sections)
        if general_summary:
            summary_parts.append(f"**SUMMARY:** {general_summary}")
    
    return '\n\n'.join(summary_parts) if summary_parts else "Could not generate structured summary."

def create_fallback_summary(sections):
    """Create a general summary when sections are not well identified"""
    global SUMMARIZER_PIPELINE
    
    # Combine all available content
    all_content = []
    for section_name, content in sections.items():
        if section_name != 'title' and len(content) > 100:
            all_content.append(content)
    
    if not all_content:
        return None
    
    # Take the most relevant parts
    combined_content = ' '.join(all_content)[:3000]
    
    try:
        result = SUMMARIZER_PIPELINE(
            combined_content,
            max_length=250,
            min_length=100,
            do_sample=False,
            truncation=True
        )
        
        summary = result[0]['summary_text'].strip()
        if summary and not summary.endswith('.'):
            summary += '.'
        if summary:
            summary = summary[0].upper() + summary[1:]
        
        return summary
    except Exception as e:
        print(f"Error in fallback summary: {e}")
        return None

def enhanced_summarizer(filepath):
    """Enhanced research paper summarizer with structured output"""
    global SUMMARIZER_PIPELINE
    
    if SUMMARIZER_PIPELINE is None:
        initialize_summarizer()
    
    try:
        print("Starting enhanced research paper summarization...")
        input_text = file_preprocessing(filepath)
        
        if not input_text.strip():
            return "Unable to extract meaningful text for summarization."
        
        print(f"Document length: {len(input_text)} characters")
        
        # Identify paper sections
        print("Identifying paper sections...")
        sections = identify_paper_sections(input_text)
        print(f"Found sections: {list(sections.keys())}")
        
        # Extract key information
        key_info = extract_key_information(input_text)
        print(f"Extracted info: {key_info}")
        
        # Create structured summary
        print("Creating structured summary...")
        structured_summary = create_structured_summary(sections, key_info)
        
        # Add a final research summary if we have good content
        if len(sections) >= 2:
            research_focus = []
            
            # Determine research focus
            if 'abstract' in sections or 'introduction' in sections:
                content = sections.get('abstract', '') + ' ' + sections.get('introduction', '')
                # Look for research indicators
                if re.search(r'(?i)(proposes?|presents?|introduces?|develops?)', content):
                    research_focus.append("This research proposes/develops new methods or approaches.")
                if re.search(r'(?i)(evaluates?|compares?|analyzes?|studies?)', content):
                    research_focus.append("This study evaluates/analyzes existing methods or phenomena.")
                if re.search(r'(?i)(improves?|enhances?|optimizes?)', content):
                    research_focus.append("This work focuses on improving existing solutions.")
            
            if research_focus:
                structured_summary += f"\n\n**RESEARCH FOCUS:** {' '.join(research_focus)}"
        
        print("Enhanced summarization completed.")
        return structured_summary
        
    except Exception as e:
        print(f"Error in enhanced summarization: {e}")
        return f"Error generating summary: {str(e)}"

def split_documents(chunk_size, knowledge_base, tokenizer_name="thenlper/gte-small"):
    """Optimized document splitting"""
    text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        AutoTokenizer.from_pretrained(tokenizer_name),
        chunk_size=chunk_size,
        chunk_overlap=int(chunk_size / 10),  # Reduced overlap for speed
        add_start_index=True,
        strip_whitespace=True,
        separators=MARKDOWN_SEPARATORS,
    )
    docs_processed = []
    for doc in knowledge_base:
        docs_processed += text_splitter.split_documents([doc])
    
    # Simple deduplication
    unique_texts = set()
    docs_processed_unique = []
    for doc in docs_processed:
        if doc.page_content not in unique_texts and len(doc.page_content.strip()) > 50:
            unique_texts.add(doc.page_content)
            docs_processed_unique.append(doc)
    
    return docs_processed_unique

def extract_text_from_pdf(file_path):
    """Optimized PDF text extraction"""
    try:
        pdf_document = fitz.open(file_path)
        text_parts = []
        
        for page_num in range(min(len(pdf_document), 50)):  # Limit to first 50 pages for speed
            page = pdf_document.load_page(page_num)
            page_text = page.get_text()
            if page_text.strip():  # Only add non-empty pages
                text_parts.append(page_text)
        
        pdf_document.close()
        full_text = "\n\n".join(text_parts)
        return clean_and_format_text(full_text)
    except Exception as e:
        print(f"Error extracting text from PDF: {e}")
        return ""

def create_knowledge_vector_database(docs_processed):
    """Optimized vector database creation"""
    try:
        print("Creating optimized embedding model...")
        embedding_model = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",  # Faster, smaller model
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
        )
        
        print("Creating FAISS index...")
        knowledge_vector_database = FAISS.from_documents(
            docs_processed[:500],  # Limit for speed
            embedding_model, 
            distance_strategy=DistanceStrategy.COSINE
        )
        print("FAISS index created successfully.")
        return knowledge_vector_database
    except Exception as e:
        print(f"Error creating vector database: {e}")
        return None

def load_model():
    """Load optimized Q&A model"""
    global READER_LLM
    with MODEL_LOADING_LOCK:
        if READER_LLM is None:
            print("Loading optimized Q&A model...")
            try:
                # Try custom model first
                READER_MODEL_NAME = "C:/Users/garla/Downloads/myapp/myapp/flask/Lamini"
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    READER_MODEL_NAME, 
                    torch_dtype=torch.float32, 
                    device_map='cpu',
                    low_cpu_mem_usage=True,
                )
                tokenizer = AutoTokenizer.from_pretrained(READER_MODEL_NAME)
                model.eval()
                
                READER_LLM = pipeline(
                    'text2text-generation', 
                    model=model, 
                    tokenizer=tokenizer,
                    max_length=150,  # Reduced for speed
                    min_length=30,
                    do_sample=False,  # Disabled for speed
                    num_beams=2,     # Reduced beams
                    early_stopping=True,
                    pad_token_id=tokenizer.eos_token_id or tokenizer.pad_token_id
                )
                print("Custom model loaded successfully.")
            except Exception as e:
                print(f"Custom model failed, using FLAN-T5: {e}")
                # Fast fallback model
                READER_LLM = pipeline(
                    'text2text-generation',
                    model='google/flan-t5-small',
                    max_length=150,
                    min_length=30,
                    do_sample=False,
                    num_beams=2,
                    early_stopping=True
                )
                print("FLAN-T5 model loaded successfully.")

def file_preprocessing(file_path: str) -> str:
    """Extract text from PDF or TXT files"""
    if file_path.lower().endswith('.pdf'):
        return extract_text_from_pdf(file_path)
    elif file_path.lower().endswith('.txt'):
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return clean_and_format_text(f.read())
    else:
        raise ValueError("Unsupported file format. Please provide a .pdf or .txt file.")

def load_dataset_and_process(file_path):
    """Optimized dataset processing"""
    try:
        print(f"Processing file: {file_path}")
        
        # Extract text directly
        text_content = file_preprocessing(file_path)
        if not text_content.strip():
            print("No meaningful content extracted.")
            return
        
        # Create document
        RAW_KNOWLEDGE_BASE = [LangchainDocument(page_content=text_content)]
        print("Document loaded successfully")

        print("Splitting documents...")
        docs_processed = split_documents(400, RAW_KNOWLEDGE_BASE)  # Smaller chunks for speed
        print(f"Created {len(docs_processed)} document chunks")

        print("Creating knowledge vector database...")
        global KNOWLEDGE_VECTOR_DATABASE
        KNOWLEDGE_VECTOR_DATABASE = create_knowledge_vector_database(docs_processed)
        
        if KNOWLEDGE_VECTOR_DATABASE:
            print("Knowledge vector database created successfully.")
        else:
            print("Failed to create knowledge vector database.")

    except Exception as e:
        print(f"Error in dataset processing: {e}")

def generate_quick_answer(query, context):
    """Generate quick, focused answers"""
    # Create a focused prompt
    prompt = f"Answer this question based on the context provided. Be concise and direct.\n\nQuestion: {query}\n\nContext: {context[:800]}\n\nAnswer:"
    return prompt

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and (file.filename.endswith('.pdf') or file.filename.endswith('.txt')):
        uploads_dir = os.path.abspath('uploads')
        os.makedirs(uploads_dir, exist_ok=True)
        file_path = os.path.join(uploads_dir, file.filename)
        file.save(file_path)

        print(f"File saved to: {file_path}")
        
        # Process dataset for Q&A
        print("Starting dataset processing...")
        load_dataset_and_process(file_path)
        
        # Generate enhanced summary
        print("Generating enhanced summary...")
        summary = enhanced_summarizer(file_path)
        
        return jsonify({
            'message': 'File successfully uploaded and processed', 
            'summary': summary,
            'status': 'ready_for_questions'
        }), 200
    else:
        return jsonify({'error': 'Unsupported file format. Please upload a .pdf or .txt file.'}), 400

@app.route('/ask', methods=['POST'])
def ask():
    """Optimized Q&A endpoint"""
    global READER_LLM, KNOWLEDGE_VECTOR_DATABASE
    
    # Load model if not already loaded
    if READER_LLM is None:
        load_model()

    user_query = request.json.get('query')
    if not user_query:
        return jsonify({'error': 'No query provided'}), 400
        
    if KNOWLEDGE_VECTOR_DATABASE:
        print(f"Processing query: {user_query}")
        start_time = time.time()
        
        try:
            # Quick retrieval with fewer documents
            retrieved_docs = KNOWLEDGE_VECTOR_DATABASE.similarity_search(
                user_query, 
                k=2,  # Reduced for speed
            )
            
            if not retrieved_docs:
                return jsonify({'answer': 'No relevant information found in the document.'}), 200
            
            # Prepare context quickly
            context = " ".join([doc.page_content for doc in retrieved_docs])[:1000]  # Limit context
            
            if not context.strip():
                return jsonify({'answer': 'Unable to find relevant context for your question.'}), 200
            
            # Generate focused prompt
            prompt = generate_quick_answer(user_query, context)
            
            print("Generating answer...")
            
            # Quick answer generation
            result = READER_LLM(
                prompt,
                max_length=120,
                min_length=20,
                do_sample=False,
                num_beams=2,
                early_stopping=True,
                truncation=True
            )
            
            answer = result[0]["generated_text"]
            
            # Clean answer
            if "Answer:" in answer:
                answer = answer.split("Answer:")[-1].strip()
            
            # Remove prompt artifacts
            if "Context:" in answer:
                answer = answer.split("Context:")[0].strip()
            
            if len(answer.strip()) < 10:
                answer = "I found relevant information but couldn't generate a complete answer. Please try rephrasing your question."
            
            processing_time = time.time() - start_time
            print(f"Answer generated in {processing_time:.2f} seconds")
            
            return jsonify({
                'answer': answer,
                'processing_time': f"{processing_time:.2f}s",
                'sources_found': len(retrieved_docs)
            })
            
        except Exception as e:
            print(f"Error in ask endpoint: {e}")
            return jsonify({'error': f'Error generating answer: {str(e)}'}), 500
    else:
        return jsonify({'error': 'Knowledge vector database is not initialized. Please upload a file first.'}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'summarizer_loaded': SUMMARIZER_PIPELINE is not None,
        'reader_loaded': READER_LLM is not None,
        'database_ready': KNOWLEDGE_VECTOR_DATABASE is not None
    })

if __name__ == '__main__':
    # Initialize models at startup
    print("Initializing optimized application...")
    initialize_summarizer()
    print("Loading Q&A model...")
    load_model()
    print("Enhanced application ready!")
    app.run(debug=True, use_reloader=False, host='0.0.0.0', port=5000)