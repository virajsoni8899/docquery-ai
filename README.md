# RAG Document Q&A System

A modern web application for querying documents using Retrieval-Augmented Generation (RAG) with LangChain, OpenAI, and ChromaDB.

## Features

- 🤖 **AI-Powered Q&A**: Ask questions about your documents using GPT-3.5-turbo
- 📚 **Document Processing**: Automatic document loading, chunking, and embedding
- 💬 **Conversational Memory**: Maintains context across multiple questions
- 🎨 **Modern UI**: Beautiful, responsive web interface
- ⚡ **Fast Retrieval**: Efficient vector search using ChromaDB

## Tech Stack

- **Backend**: Flask (Python)
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **AI/ML**: LangChain, OpenAI GPT-3.5-turbo
- **Vector DB**: ChromaDB
- **Embeddings**: Hugging Face Sentence Transformers

## Installation

1. **Clone or navigate to the project directory**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up your OpenAI API key**:
   
   Create a `.env` file in the project root:
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   ```
   
   Or get your API key from: https://platform.openai.com/api-keys

## Running the Application

1. **Start the Flask server**:
   ```bash
   python app.py
   ```

2. **Open your browser** and navigate to:
   ```
   http://localhost:5000
   ```

3. **Start asking questions** about your documents!

## Project Structure

```
rag/
├── app.py                 # Flask backend server
├── main.py                # RAG core functionality
├── requirements.txt        # Python dependencies
├── .env                   # Environment variables (create this)
├── companyPolicies.txt    # Sample document
├── templates/
│   └── index.html        # Frontend HTML
└── static/
    ├── css/
    │   └── style.css     # Styling
    └── js/
        └── app.js        # Frontend JavaScript
```

## Usage

1. The application automatically loads and processes the document on startup
2. Type your question in the input box
3. Press Enter or click the send button
4. The AI will retrieve relevant information from the document and provide an answer
5. You can ask follow-up questions - the system maintains conversation context

## Example Questions

- "What is mobile policy?"
- "Can you summarize the document?"
- "What are the key points about recruitment?"
- "List the main policies mentioned"

## Customization

### Using Your Own Document

1. Replace `companyPolicies.txt` with your document
2. Update the `load_document()` function in `main.py` if needed
3. Restart the server

### Changing the LLM Model

Edit `app.py` and modify the `initialize_llm()` call:
```python
llm = initialize_llm(model_name="gpt-4", temperature=0.5, max_tokens=512)
```

## Troubleshooting

- **Import errors**: Make sure all dependencies are installed (`pip install -r requirements.txt`)
- **API key errors**: Verify your `.env` file has the correct `OPENAI_API_KEY`
- **Port already in use**: Change the port in `app.py` (default: 5000)

## License

This project is open source and available for educational purposes.

## Credits

Built with:
- [LangChain](https://www.langchain.com/)
- [OpenAI](https://openai.com/)
- [ChromaDB](https://www.trychroma.com/)
- [Flask](https://flask.palletsprojects.com/)

