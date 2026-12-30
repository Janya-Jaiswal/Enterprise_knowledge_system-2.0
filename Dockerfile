# 1. Start from an official lightweight Python 3.12 image
FROM python:3.12-slim

# 2. Set the working folder inside the container
WORKDIR /app

# 3. Copy and install Python dependencies first (cached for faster rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Download NLTK data needed by src/nlp.py
RUN python -c "import nltk; nltk.download('wordnet'); nltk.download('stopwords'); nltk.download('omw-1.4')"

# 5. Copy the backend and RAG/NLP source code into the container
COPY src/ ./src/
COPY backend/ ./backend/

# 6. Create folders for PDFs and ChromaDB vector store
RUN mkdir -p data/pdf data/vector_store

# 7. Expose port 8000 for the FastAPI server
EXPOSE 8000

# 8. Start the FastAPI app when the container runs
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
