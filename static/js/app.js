// RAG Chat Application JavaScript

class RAGChat {
    constructor() {
        this.chatHistory = [];
        this.selectedFile = null;
        this.selectedUrl = null;
        this.initializeElements();
        this.attachEventListeners();
    }

    initializeElements() {
        this.chatMessages = document.getElementById('chatMessages');
        this.questionInput = document.getElementById('questionInput');
        this.sendButton = document.getElementById('sendButton');
        this.loadingOverlay = document.getElementById('loadingOverlay');
        this.loadingText = document.getElementById('loadingText');
        
        // Document upload elements
        this.uploadContent = document.getElementById('uploadContent');
        this.fileUpload = document.getElementById('fileUpload');
        this.fileInfo = document.getElementById('fileInfo');
        this.urlInput = document.getElementById('urlInput');
        this.loadUrlButton = document.getElementById('loadUrlButton');
        this.processDocumentButton = document.getElementById('processDocumentButton');
    }

    attachEventListeners() {
        // Send button click
        this.sendButton.addEventListener('click', () => this.sendMessage());

        // Enter key to send, Shift+Enter for new line
        this.questionInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.sendMessage();
            }
        });

        // Auto-resize textarea
        this.questionInput.addEventListener('input', () => {
            this.questionInput.style.height = 'auto';
            this.questionInput.style.height = this.questionInput.scrollHeight + 'px';
        });

        // Example questions click
        const exampleQuestions = document.querySelectorAll('.example-questions li');
        exampleQuestions.forEach(li => {
            li.addEventListener('click', () => {
                this.questionInput.value = li.textContent.trim();
                this.questionInput.focus();
            });
        });

        // Document upload toggle - removed since it's always visible now
        // The upload section is now always visible in the sidebar

        // File upload
        this.fileUpload.addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (file) {
                this.selectedFile = file;
                this.selectedUrl = null;
                this.urlInput.value = '';
                this.fileInfo.textContent = `Selected: ${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`;
                this.fileInfo.classList.add('has-file');
                this.updateProcessButton();
            }
        });

        // URL input - Enter key to load
        this.urlInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                this.loadUrlButton.click();
            }
        });

        // URL input - clear file selection when typing
        this.urlInput.addEventListener('input', () => {
            if (this.urlInput.value.trim()) {
                this.selectedFile = null;
                this.fileUpload.value = '';
                this.fileInfo.textContent = '';
                this.fileInfo.classList.remove('has-file');
                this.updateProcessButton();
            }
        });

        // Load URL button
        this.loadUrlButton.addEventListener('click', () => {
            const url = this.urlInput.value.trim();
            if (url) {
                this.selectedUrl = url;
                this.selectedFile = null;
                this.fileUpload.value = '';
                this.fileInfo.textContent = '';
                this.fileInfo.classList.remove('has-file');
                this.fileInfo.textContent = `URL loaded: ${url}`;
                this.fileInfo.classList.add('has-file');
                this.updateProcessButton();
            }
        });

        // Process document button
        this.processDocumentButton.addEventListener('click', () => this.processDocument());
    }

    updateProcessButton() {
        this.processDocumentButton.disabled = !this.selectedFile && !this.selectedUrl;
    }

    async sendMessage() {
        const question = this.questionInput.value.trim();
        
        if (!question) {
            return;
        }

        // Disable input while processing
        this.setLoading(true);
        
        // Add user message to UI
        this.addMessage('user', question);
        
        // Clear input
        this.questionInput.value = '';
        this.questionInput.style.height = 'auto';
        
        // Remove welcome message if present
        const welcomeMessage = document.querySelector('.welcome-message');
        if (welcomeMessage) {
            welcomeMessage.remove();
        }

        try {
            // Format chat history for API
            const formattedHistory = this.chatHistory.map(msg => ({
                role: msg.role,
                content: msg.content
            }));

            // Send request to backend
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    question: question,
                    chat_history: formattedHistory
                })
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'An error occurred');
            }

            // Add bot response to UI
            this.addMessage('bot', data.answer);
            
            // Update chat history
            this.chatHistory.push({ role: 'user', content: question });
            this.chatHistory.push({ role: 'assistant', content: data.answer });

        } catch (error) {
            console.error('Error:', error);
            this.addMessage('bot', `Sorry, I encountered an error: ${error.message}`, true);
        } finally {
            this.setLoading(false);
            this.questionInput.focus();
        }
    }

    addMessage(role, content, isError = false) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${role}`;
        
        const avatar = document.createElement('div');
        avatar.className = 'message-avatar';
        avatar.textContent = role === 'user' ? '👤' : '🤖';
        
        const messageContent = document.createElement('div');
        messageContent.className = 'message-content';
        
        const messageText = document.createElement('div');
        messageText.className = 'message-text';
        messageText.textContent = content;
        
        const messageTime = document.createElement('div');
        messageTime.className = 'message-time';
        messageTime.textContent = new Date().toLocaleTimeString();
        
        messageContent.appendChild(messageText);
        messageContent.appendChild(messageTime);
        
        messageDiv.appendChild(avatar);
        messageDiv.appendChild(messageContent);
        
        if (isError) {
            messageContent.style.background = 'var(--error-color)';
        }
        
        this.chatMessages.appendChild(messageDiv);
        
        // Scroll to bottom
        this.chatMessages.scrollTop = this.chatMessages.scrollHeight;
        
        // Smooth scroll animation
        messageDiv.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    setLoading(loading, message = 'Processing your question...') {
        if (loading) {
            this.loadingText.textContent = message;
            this.loadingOverlay.classList.add('active');
            this.sendButton.disabled = true;
            this.questionInput.disabled = true;
            this.processDocumentButton.disabled = true;
        } else {
            this.loadingOverlay.classList.remove('active');
            this.sendButton.disabled = false;
            this.questionInput.disabled = false;
            this.updateProcessButton();
        }
    }

    async processDocument() {
        if (!this.selectedFile && !this.selectedUrl) {
            return;
        }

        this.setLoading(true, 'Processing document... This may take a moment.');

        try {
            let response;
            
            if (this.selectedFile) {
                // Upload file
                const formData = new FormData();
                formData.append('file', this.selectedFile);
                
                response = await fetch('/api/upload', {
                    method: 'POST',
                    body: formData
                });
            } else if (this.selectedUrl) {
                // Process URL
                response = await fetch('/api/load-url', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ url: this.selectedUrl })
                });
            }

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Failed to process document');
            }

            // Show success message
            this.addMessage('bot', `✅ Document processed successfully! You can now ask questions about it.`, false);
            
            // Clear selections
            this.selectedFile = null;
            this.selectedUrl = null;
            this.fileUpload.value = '';
            this.urlInput.value = '';
            this.fileInfo.textContent = '';
            this.fileInfo.classList.remove('has-file');
            this.updateProcessButton();

            // Clear chat history since we have a new document
            this.chatHistory = [];
            const welcomeMessage = document.querySelector('.welcome-message');
            if (welcomeMessage) {
                welcomeMessage.remove();
            }

        } catch (error) {
            console.error('Error processing document:', error);
            this.addMessage('bot', `❌ Error processing document: ${error.message}`, true);
        } finally {
            this.setLoading(false);
        }
    }
}

// Initialize the chat when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new RAGChat();
    
    // Check API health
    fetch('/api/health')
        .then(response => response.json())
        .then(data => {
            if (!data.rag_initialized) {
                console.warn('RAG system not initialized');
            }
        })
        .catch(error => {
            console.error('Health check failed:', error);
        });
});

