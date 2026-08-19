# Multimodal RAG

A Python project that combines **text search** with **multimodal AI** to answer questions about PDF documents using both text and images.

## How It Works

Two approaches:

1. **Hybrid RAG** - Search uses text captions; the AI model sees the actual images when answering
2. **Full Multimodal RAG** - Search happens in a shared text-image vector space (using CLIP embeddings)

## Features

- Extract text and images from PDF files
- Create searchable embeddings for both modalities
- Query documents with natural language
- Get answers grounded in relevant context

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from multimodal_rag import extract_pdf, search, ask_half_rag

# Load your PDF
chunks = extract_pdf("your_document.pdf")

# Ask a question
answer, context = ask_half_rag("Where is the company headquartered?")
print(answer)
```

## API Keys

Set your Google API key as an environment variable:

```bash
export GOOGLE_API_KEY="your-api-key-here"
```

Then update the code to use it:

```python
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)
```

## Project Structure

```
multimodal-rag/
├── multimodal_rag.py      # Main code
├── requirements.txt       # Dependencies
├── README.md             # This file
└── examples/
    └── sample_queries.py # Example usage
```

## Dependencies

- `langchain-google-genai` - Gemini API integration
- `sentence-transformers` - Text embeddings
- `faiss-cpu` - Vector search
- `pymupdf` - PDF reading
- `Pillow` - Image handling

## Example Queries

```python
ask_half_rag("Which month had the highest revenue?")
ask_half_rag("What are the main risk factors?")
ask_full_rag("Which month had the lowest net profit?")
```

## License

MIT
