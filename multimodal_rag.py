"""
Multimodal RAG - Search PDFs using text and images
"""

import os
import base64
import io
import fitz
import faiss
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage


def get_llm():
    """Initialize Gemini LLM with API key from environment"""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable not set")
    
    return ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        google_api_key=api_key
    )


def split_text(text, size=200):
    """Break text into chunks of ~size words"""
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]


def extract_pdf(pdf_path):
    """Extract text and images from a PDF file"""
    doc = fitz.open(pdf_path)
    chunks = []
    
    for page_num, page in enumerate(doc):
        # Extract text
        text = page.get_text().strip()
        for piece in split_text(text):
            if piece:
                chunks.append({
                    "type": "text",
                    "content": piece,
                    "page": page_num
                })
        
        # Extract images
        for img in page.get_images(full=True):
            pix = fitz.Pixmap(doc, img[0])
            # Fix color space issues
            if pix.n > 4:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            # Convert to base64
            b64 = base64.b64encode(pix.tobytes("png")).decode()
            chunks.append({
                "type": "image",
                "content": b64,
                "page": page_num
            })
    
    return chunks


def describe_image(b64, llm):
    """Generate a caption for an image using Gemini"""
    message = HumanMessage(
        content=[
            {"type": "text", "text": "Describe this image in one sentence."},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"}
            },
        ]
    )
    
    resp = llm.invoke([message])
    
    # Handle response format
    if isinstance(resp.content, list):
        answer = " ".join([part["text"] for part in resp.content if "text" in part])
    else:
        answer = resp.content
    
    return answer.strip()


def build_index_hybrid(chunks, llm):
    """Build FAISS index for hybrid RAG (text captions for images)"""
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    to_embed = []
    
    for c in chunks:
        if c["type"] == "text":
            to_embed.append(c["content"])
        else:
            # Generate caption for image
            c["caption"] = describe_image(c["content"], llm)
            to_embed.append(c["caption"])
    
    vecs = embedder.encode(to_embed, normalize_embeddings=True)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(np.array(vecs, dtype="float32"))
    
    return index, embedder, chunks


def build_index_full_multimodal(chunks):
    """Build FAISS index for full multimodal RAG (shared embedding space)"""
    clip = SentenceTransformer("clip-ViT-B-32")
    
    all_vecs = [None] * len(chunks)
    text_to_encode = []
    image_to_encode = []
    text_indices = []
    image_indices = []
    
    # Separate by modality
    for i, c in enumerate(chunks):
        if c["type"] == "text":
            text_to_encode.append(c["content"])
            text_indices.append(i)
        else:
            # Convert base64 to PIL Image
            img_bytes = base64.b64decode(c["content"])
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            image_to_encode.append(img)
            image_indices.append(i)
    
    # Encode text
    if text_to_encode:
        text_vectors = clip.encode(text_to_encode, normalize_embeddings=True)
        for i, vec in zip(text_indices, text_vectors):
            all_vecs[i] = vec
    
    # Encode images
    if image_to_encode:
        image_vectors = clip.encode(image_to_encode, normalize_embeddings=True)
        for i, vec in zip(image_indices, image_vectors):
            all_vecs[i] = vec
    
    vecs = np.array(all_vecs, dtype="float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    
    return index, clip, chunks


def search(query, index, embedder):
    """Search for top-k relevant chunks"""
    q = embedder.encode([query], normalize_embeddings=True)
    _, ids = index.search(np.array(q, dtype="float32"), k=3)
    return ids[0]


def ask_hybrid_rag(pdf_path, query, llm=None, index=None, embedder=None, chunks=None):
    """
    Hybrid approach: text search + multimodal generation
    Searches using text captions, but passes actual images to the model
    """
    if llm is None:
        llm = get_llm()
    
    # Build index if not provided
    if index is None:
        chunks = extract_pdf(pdf_path)
        index, embedder, chunks = build_index_hybrid(chunks, llm)
    
    # Search
    ids = search(query, index, embedder)
    hits = [chunks[i] for i in ids]
    
    # Build multimodal message
    content_parts = [
        {"type": "text", "text": f"Answer using only this context.\n\nQ: {query}"}
    ]
    
    for h in hits:
        if h["type"] == "text":
            content_parts.append({"type": "text", "text": h["content"]})
        else:
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{h['content']}"}
            })
    
    # Get answer
    message = HumanMessage(content=content_parts)
    resp = llm.invoke([message])
    
    return resp.content, content_parts


def ask_full_multimodal_rag(pdf_path, query, llm=None, index=None, embedder=None, chunks=None):
    """
    Full multimodal approach: search and generation both in shared embedding space
    Uses CLIP for text-image embeddings
    """
    if llm is None:
        llm = get_llm()
    
    # Build index if not provided
    if index is None:
        chunks = extract_pdf(pdf_path)
        index, embedder, chunks = build_index_full_multimodal(chunks)
    
    # Search
    ids = search(query, index, embedder)
    hits = [chunks[i] for i in ids]
    
    # Build message
    content_parts = [
        f"Answer using only this context.\n\nQ: {query}"
    ]
    
    for h in hits:
        if h["type"] == "text":
            content_parts.append(h["content"])
        else:
            content_parts.append({
                "type": "image_url",
                "image_url": f"data:image/png;base64,{h['content']}"
            })
    
    # Get answer
    resp = llm.invoke(content_parts)
    
    return resp.content
