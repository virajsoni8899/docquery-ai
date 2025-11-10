"""
Flask Backend for RAG Application
"""
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import uuid
from werkzeug.utils import secure_filename
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from main import (
    setup_openai, load_document, split_document, split_documents,
    create_vectorstore, initialize_llm, create_qa_with_memory,
    load_document_from_file, load_document_from_url
)

load_dotenv()

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'doc', 'docx', 'txt'}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB

# Create uploads directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Global variables to store initialized components
qa_chain = None
llm = None
docsearch = None

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def initialize_rag_system():
    """Initialize the RAG system once at startup"""
    global qa_chain, llm, docsearch
    
    try:
        print("Initializing RAG system...")
        
        # Setup OpenAI
        setup_openai()
        
        # Load document
        filename = load_document()
        
        # Split document
        texts = split_document(filename)
        
        # Create vectorstore
        docsearch = create_vectorstore(texts)
        
        # Initialize LLM
        llm = initialize_llm(model_name="gpt-3.5-turbo", temperature=0.5, max_tokens=512)
        
        # Create Q&A chain with memory
        qa_chain = create_qa_with_memory(llm, docsearch)
        
        print("✓ RAG system initialized successfully")
        return True
    except Exception as e:
        print(f"❌ Error initializing RAG system: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat requests"""
    global qa_chain
    
    if qa_chain is None:
        return jsonify({
            'error': 'RAG system not initialized. Please restart the server.'
        }), 500
    
    try:
        data = request.json
        question = data.get('question', '').strip()
        chat_history = data.get('chat_history', [])
        
        if not question:
            return jsonify({'error': 'Question is required'}), 400
        
        # Convert chat history format to LangChain message format
        formatted_history = []
        for msg in chat_history:
            if isinstance(msg, dict):
                if msg.get('role') == 'user':
                    formatted_history.append(HumanMessage(content=msg.get('content', '')))
                elif msg.get('role') == 'assistant':
                    formatted_history.append(AIMessage(content=msg.get('content', '')))
            elif isinstance(msg, tuple):
                # Convert tuple format to message format
                if msg[0] == 'human':
                    formatted_history.append(HumanMessage(content=msg[1]))
                elif msg[0] == 'ai':
                    formatted_history.append(AIMessage(content=msg[1]))
            else:
                formatted_history.append(msg)
        
        # Invoke the QA chain
        result = qa_chain.invoke({
            "question": question,
            "chat_history": formatted_history
        })
        
        answer = result if isinstance(result, str) else result.get('answer', str(result))
        
        return jsonify({
            'answer': answer,
            'status': 'success'
        })
        
    except Exception as e:
        print(f"Error in chat endpoint: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': f'An error occurred: {str(e)}'
        }), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'rag_initialized': qa_chain is not None
    })

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Handle file upload and process document"""
    global qa_chain, llm, docsearch
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not supported. Please upload PDF, Word, or text files.'}), 400
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        # Add unique identifier to avoid conflicts
        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(file_path)
        
        print(f"File uploaded: {file_path}")
        
        # Setup OpenAI if not already done
        if llm is None:
            setup_openai()
            llm = initialize_llm(model_name="gpt-3.5-turbo", temperature=0.5, max_tokens=512)
        
        # Load document
        documents = load_document_from_file(file_path)
        
        # Split document
        texts = split_documents(documents)
        
        # Create vectorstore
        docsearch = create_vectorstore(texts)
        
        # Create Q&A chain with memory
        qa_chain = create_qa_with_memory(llm, docsearch)
        
        # Clean up uploaded file (optional - you might want to keep it)
        # os.remove(file_path)
        
        return jsonify({
            'message': 'Document processed successfully',
            'filename': filename,
            'chunks': len(texts)
        })
        
    except Exception as e:
        print(f"Error processing file: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': f'Failed to process document: {str(e)}'
        }), 500

@app.route('/api/load-url', methods=['POST'])
def load_url():
    """Handle URL-based document loading"""
    global qa_chain, llm, docsearch
    
    try:
        data = request.json
        url = data.get('url', '').strip()
        
        if not url:
            return jsonify({'error': 'URL is required'}), 400
        
        print(f"Loading document from URL: {url}")
        
        # Setup OpenAI if not already done
        if llm is None:
            setup_openai()
            llm = initialize_llm(model_name="gpt-3.5-turbo", temperature=0.5, max_tokens=512)
        
        # Generate unique filename for downloaded file
        unique_filename = f"{uuid.uuid4().hex}_downloaded"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Download and load document
        documents = load_document_from_url(url, output_filename=file_path)
        
        # Split document
        texts = split_documents(documents)
        
        # Create vectorstore
        docsearch = create_vectorstore(texts)
        
        # Create Q&A chain with memory
        qa_chain = create_qa_with_memory(llm, docsearch)
        
        return jsonify({
            'message': 'Document processed successfully',
            'url': url,
            'chunks': len(texts)
        })
        
    except Exception as e:
        print(f"Error processing URL: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': f'Failed to process document from URL: {str(e)}'
        }), 500

if __name__ == '__main__':
    # Initialize RAG system on startup
    if initialize_rag_system():
        print("\n" + "=" * 60)
        print("🚀 RAG Application Server Starting...")
        print("=" * 60)
        print("Open http://localhost:5000 in your browser")
        print("=" * 60 + "\n")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to initialize RAG system. Please check your configuration.")

