def rerank_chunks(query: str, chunks):
    scored = []
    q_words = set(query.lower().split())

    for c in chunks:
        text = c["content"].lower()
        overlap = len([w for w in q_words if w in text])
        scored.append((overlap, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored]
