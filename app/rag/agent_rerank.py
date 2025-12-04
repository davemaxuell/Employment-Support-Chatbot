import math
from collections import Counter

def rerank_chunks(query: str, chunks):
    """
    Enhanced reranking using BM25-inspired scoring.
    Combines semantic similarity (from Pinecone) with keyword relevance.
    """
    if not chunks:
        return chunks
    
    # Tokenize query
    q_words = query.lower().split()
    q_word_counts = Counter(q_words)
    
    # Calculate document frequency for IDF
    doc_freq = Counter()
    total_docs = len(chunks)
    
    for c in chunks:
        words_in_doc = set(c["content"].lower().split())
        for word in q_word_counts:
            if word in words_in_doc:
                doc_freq[word] += 1
    
    # BM25 parameters
    k1 = 1.5  # Term frequency saturation parameter
    b = 0.75  # Length normalization parameter
    
    # Calculate average document length
    avg_doc_len = sum(len(c["content"].split()) for c in chunks) / total_docs
    
    scored = []
    for c in chunks:
        doc_text = c["content"].lower()
        doc_words = doc_text.split()
        doc_len = len(doc_words)
        word_counts = Counter(doc_words)
        
        # BM25 score calculation
        bm25_score = 0.0
        for word in q_word_counts:
            if word in word_counts:
                # Term frequency
                tf = word_counts[word]
                # Inverse document frequency
                idf = math.log((total_docs - doc_freq[word] + 0.5) / (doc_freq[word] + 0.5) + 1.0)
                # BM25 formula
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * (doc_len / avg_doc_len))
                bm25_score += idf * (numerator / denominator)
        
        # Get semantic similarity score from Pinecone (0-1 range)
        semantic_score = c.get("score", 0.5)  # Default 0.5 if not present
        
        # Hybrid scoring: 60% semantic, 40% keyword (BM25)
        # Normalize BM25 to 0-1 range (approximate)
        normalized_bm25 = min(bm25_score / 10.0, 1.0)
        
        hybrid_score = (0.6 * semantic_score) + (0.4 * normalized_bm25)
        
        scored.append((hybrid_score, bm25_score, semantic_score, c))
    
    # Sort by hybrid score (highest first)
    scored.sort(key=lambda x: x[0], reverse=True)
    
    # Debug: Print top 3 scores
    print(f"DEBUG: [Reranking] Top 3 scores:")
    for i, (hybrid, bm25, semantic, c) in enumerate(scored[:3], 1):
        preview = c["content"][:50].replace('\n', ' ')
        print(f"  {i}. Hybrid={hybrid:.3f} (BM25={bm25:.2f}, Semantic={semantic:.3f}) | {preview}...")
    
    return [c for _, _, _, c in scored]
