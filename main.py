import warnings
warnings.filterwarnings("ignore")

from langchain_community.document_loaders import TextLoader, PyPDFLoader
try:
    from langchain_community.document_loaders import Docx2txtLoader
except ImportError:
    # Fallback for older versions or if Docx2txtLoader is not available
    try:
        from langchain_community.document_loaders import UnstructuredWordDocumentLoader as Docx2txtLoader
    except ImportError:
        # If neither is available, we'll handle it in the function
        Docx2txtLoader = None
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

import wget
import os
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables
load_dotenv()

# ============================================================================
# STEP 3: Configuration
# ============================================================================
def setup_openai():
    """Initialize OpenAI API key"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        # Alternative: Set directly (less secure)
        api_key = input("Enter your OpenAI API key: ").strip()
        os.environ["OPENAI_API_KEY"] = api_key
    
    if not api_key:
        raise ValueError("OpenAI API key is required. Set it in .env file or enter it above.")
    
    print("✓ OpenAI API key configured")
    return api_key

# ============================================================================
# STEP 4: Load the document
# ============================================================================
def load_document(url=None, filename=None):
    """Download and load the document"""
    if filename is None:
        filename = 'companyPolicies.txt'
    
    if url is None:
        url = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/6JDbUb_L3egv_eOkouY71A.txt'
    
    # Download if file doesn't exist
    if not os.path.exists(filename):
        print(f"Downloading document from {url}...")
        wget.download(url, out=filename)
        print(f"\n✓ File downloaded: {filename}")
    else:
        print(f"✓ File already exists: {filename}")
    
    # View first part of document (only for text files)
    if filename.endswith('.txt'):
        try:
            with open(filename, 'r', encoding='utf-8') as file:
                contents = file.read()
                print(f"\nDocument preview (first 300 chars):")
                print("-" * 50)
                print(contents[:300] + "...")
                print("-" * 50)
        except Exception as e:
            print(f"Could not preview document: {e}")
    
    return filename

def load_document_from_file(file_path):
    """Load document from an uploaded file (PDF, Word, or text)"""
    file_path = Path(file_path)
    file_ext = file_path.suffix.lower()
    
    print(f"Loading document: {file_path}")
    
    try:
        if file_ext == '.pdf':
            loader = PyPDFLoader(str(file_path))
            documents = loader.load()
        elif file_ext in ['.doc', '.docx']:
            if Docx2txtLoader is None:
                # Try using docx2txt library directly
                import docx2txt
                text = docx2txt.process(str(file_path))
                from langchain_core.documents import Document
                documents = [Document(page_content=text)]
            else:
                loader = Docx2txtLoader(str(file_path))
                documents = loader.load()
        elif file_ext == '.txt':
            loader = TextLoader(str(file_path), encoding='utf-8')
            documents = loader.load()
        else:
            raise ValueError(f"Unsupported file type: {file_ext}")
        
        print(f"✓ Document loaded: {len(documents)} pages/chunks")
        return documents
    except Exception as e:
        print(f"Error loading document: {e}")
        import traceback
        traceback.print_exc()
        raise

def load_document_from_url(url, output_filename=None):
    """Download and load document from URL"""
    if output_filename is None:
        # Generate filename from URL
        output_filename = url.split('/')[-1]
        if not output_filename or '.' not in output_filename:
            output_filename = 'downloaded_document.pdf'
    
    # Ensure output_filename has proper extension
    file_path = Path(output_filename)
    if not file_path.suffix:
        # Try to determine extension from URL
        if '.pdf' in url.lower():
            output_filename = str(file_path) + '.pdf'
        elif '.docx' in url.lower() or '.doc' in url.lower():
            output_filename = str(file_path) + '.docx'
        else:
            output_filename = str(file_path) + '.pdf'  # Default to PDF
    
    print(f"Downloading document from {url}...")
    try:
        wget.download(url, out=output_filename)
        print(f"\n✓ File downloaded: {output_filename}")
    except Exception as e:
        print(f"Error downloading file: {e}")
        raise
    
    # Load the downloaded file
    return load_document_from_file(output_filename)

# ============================================================================
# STEP 5: Split the document into chunks
# ============================================================================
def split_document(filename):
    """Split document into chunks"""
    print("\nSplitting document into chunks...")
    loader = TextLoader(filename, encoding='utf-8')
    documents = loader.load()
    
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    
    print(f"✓ Document split into {len(texts)} chunks")
    return texts

def split_documents(documents):
    """Split documents into chunks"""
    print("\nSplitting document into chunks...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    
    print(f"✓ Document split into {len(texts)} chunks")
    return texts

# ============================================================================
# STEP 6: Embedding and storing
# ============================================================================
def create_vectorstore(texts):
    """Create embeddings and store in vector database"""
    print("\nCreating embeddings and storing in vector database...")
    embeddings = HuggingFaceEmbeddings()
    docsearch = Chroma.from_documents(texts, embeddings)
    print("✓ Document ingested successfully")
    return docsearch

# ============================================================================
# STEP 7: Initialize LLM
# ============================================================================
def initialize_llm(model_name="gpt-3.5-turbo", temperature=0.5, max_tokens=256):
    """Initialize OpenAI LLM"""
    print(f"\nInitializing {model_name}...")
    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens
    )
    print("✓ OpenAI LLM initialized successfully")
    return llm

# ============================================================================
# STEP 8: Basic Q&A Chain
# ============================================================================
def create_basic_qa_chain(llm, docsearch):
    """Create basic Q&A chain using LangChain 1.0+ Runnable API"""
    retriever = docsearch.as_retriever()
    
    # Create the prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Use the following pieces of context to answer the question. If you don't know the answer, just say that you don't know.\n\n{context}"),
        ("human", "{question}")
    ])
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # Create the chain using Runnable API
    def create_qa_chain_input(question):
        docs = retriever.invoke(question)
        return {
            "context": format_docs(docs),
            "question": question
        }
    
    qa = (
        RunnableLambda(create_qa_chain_input)
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return qa

# ============================================================================
# STEP 9: Q&A Chain with Prompt Template
# ============================================================================
def create_qa_with_prompt(llm, docsearch):
    """Create Q&A chain with custom prompt"""
    retriever = docsearch.as_retriever()
    
    # Custom prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Use the information from the document to answer the question at the end. If you don't know the answer, just say that you don't know, definitely do not try to make up an answer.\n\n{context}"),
        ("human", "{question}")
    ])
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # Create the chain using Runnable API
    def create_qa_chain_input(question):
        docs = retriever.invoke(question)
        return {
            "context": format_docs(docs),
            "question": question
        }
    
    qa = (
        RunnableLambda(create_qa_chain_input)
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return qa

# ============================================================================
# STEP 10: Q&A Chain with Memory
# ============================================================================
def create_qa_with_memory(llm, docsearch):
    """Create Q&A chain with conversation memory"""
    retriever = docsearch.as_retriever()
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # Create the QA prompt with chat history
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "Use the following pieces of context to answer the question. If you don't know the answer, just say that you don't know.\n\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])
    
    # Create the chain using Runnable API with memory
    def create_qa_chain_input_with_memory(input_data):
        question = input_data["question"]
        chat_history = input_data.get("chat_history", [])
        docs = retriever.invoke(question)
        return {
            "context": format_docs(docs),
            "question": question,
            "chat_history": chat_history
        }
    
    qa = (
        RunnableLambda(create_qa_chain_input_with_memory)
        | qa_prompt
        | llm
        | StrOutputParser()
    )
    
    return qa

# ============================================================================
# STEP 11: Interactive Agent
# ============================================================================
def run_qa_agent(llm, docsearch):
    """Run interactive Q&A agent"""
    retriever = docsearch.as_retriever()
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # Create the QA prompt with chat history
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "Use the following pieces of context to answer the question. If you don't know the answer, just say that you don't know.\n\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])
    
    # Create the chain using Runnable API with memory
    def create_qa_chain_input_with_memory(input_data):
        question = input_data["question"]
        chat_history = input_data.get("chat_history", [])
        docs = retriever.invoke(question)
        return {
            "context": format_docs(docs),
            "question": question,
            "chat_history": chat_history
        }
    
    qa = (
        RunnableLambda(create_qa_chain_input_with_memory)
        | qa_prompt
        | llm
        | StrOutputParser()
    )
    
    chat_history = []
    
    print("\n" + "=" * 60)
    print("🤖 RAG Agent Started!")
    print("=" * 60)
    print("Type 'quit', 'exit', or 'bye' to stop.\n")
    
    while True:
        query = input("Question: ").strip()
        
        if not query:
            continue
            
        if query.lower() in ["quit", "exit", "bye"]:
            print("\n👋 Goodbye!")
            break
        
        try:
            result = qa.invoke({
                "question": query,
                "chat_history": chat_history
            })
            answer = result
            chat_history.append(HumanMessage(content=query))
            chat_history.append(AIMessage(content=answer))
            print(f"\n💬 Answer: {answer}\n")
            print("-" * 60)
        except Exception as e:
            print(f"\n❌ Error: {str(e)}\n")
            import traceback
            traceback.print_exc()

# ============================================================================
# STEP 12: Test Functions
# ============================================================================
def test_basic_qa(qa):
    """Test basic Q&A"""
    print("\n" + "=" * 60)
    print("Testing Basic Q&A")
    print("=" * 60)
    
    queries = [
        "what is mobile policy?",
        "Can you summarize the document for me?"
    ]
    
    for query in queries:
        print(f"\n❓ Question: {query}")
        result = qa.invoke(query)
        print(f"💬 Answer: {result}")
        print("-" * 60)

def test_qa_with_prompt(qa):
    """Test Q&A with prompt"""
    print("\n" + "=" * 60)
    print("Testing Q&A with Prompt Template")
    print("=" * 60)
    
    query = "Can I eat in company vehicles?"
    print(f"\n❓ Question: {query}")
    result = qa.invoke(query)
    print(f"💬 Answer: {result}")
    print("-" * 60)

def test_qa_with_memory(qa):
    """Test Q&A with memory"""
    print("\n" + "=" * 60)
    print("Testing Q&A with Memory")
    print("=" * 60)
    
    chat_history = []
    
    queries = [
        "What is mobile policy?",
        "List points in it?",
        "What is the aim of it?"
    ]
    
    for query in queries:
        print(f"\n❓ Question: {query}")
        result = qa.invoke({"question": query, "chat_history": chat_history})
        answer = result
        chat_history.append(HumanMessage(content=query))
        chat_history.append(AIMessage(content=answer))
        print(f"💬 Answer: {answer}")
        print("-" * 60)

# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """Main function to run the RAG application"""
    print("=" * 60)
    print("🚀 RAG Application - Document Summarization")
    print("=" * 60)
    
    try:
        # Step 1: Setup OpenAI
        setup_openai()
        
        # Step 2: Load document
        filename = load_document()
        
        # Step 3: Split document
        texts = split_document(filename)
        
        # Step 4: Create vectorstore
        docsearch = create_vectorstore(texts)
        
        # Step 5: Initialize LLM
        llm = initialize_llm(model_name="gpt-3.5-turbo", temperature=0.5, max_tokens=512)
        
        # Step 6: Test basic Q&A
        print("\n" + "=" * 60)
        print("Choose an option:")
        print("1. Test Basic Q&A")
        print("2. Test Q&A with Prompt Template")
        print("3. Test Q&A with Memory")
        print("4. Run Interactive Agent")
        print("=" * 60)
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == "1":
            qa = create_basic_qa_chain(llm, docsearch)
            test_basic_qa(qa)
        elif choice == "2":
            qa = create_qa_with_prompt(llm, docsearch)
            test_qa_with_prompt(qa)
        elif choice == "3":
            qa = create_qa_with_memory(llm, docsearch)
            test_qa_with_memory(qa)
        elif choice == "4":
            run_qa_agent(llm, docsearch)
        else:
            print("Invalid choice. Running interactive agent by default...")
            run_qa_agent(llm, docsearch)
            
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()