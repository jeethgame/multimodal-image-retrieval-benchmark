# Interpretation

Easy reading guide:
- Rows compare methods: CLIP vs Manual vs VLM.
- Columns compare similarity metrics: cosine vs euclidean vs dot_product.
- Higher value means better retrieval.

Key findings:
- Best Top-1: Manual + cosine = 0.8000
- Best Top-3: Manual + cosine = 0.8400
- Best Top-5: Manual + cosine = 0.8800
- Best MRR: Manual + cosine = 0.8362
- Best overall method trend: Manual (Top-1), Manual (MRR).

Metric-isolation note: embeddings are stored as raw model outputs. Cosine normalizes only within its scorer; Euclidean distance and dot product operate on raw vectors.
