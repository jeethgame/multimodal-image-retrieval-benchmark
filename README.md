# Restaurant Image Retrieval Benchmark

## Project Overview
This project benchmarks three retrieval approaches on a restaurant image corpus:
1. CLIP Image Embeddings
2. Manual Human-Written Caption Embeddings
3. VLM (GPT-generated) Caption Embeddings

Each method is evaluated with three similarity metrics:
- cosine
- euclidean
- dot product

Embeddings are stored without L2 normalization. Cosine similarity performs its
own normalization at scoring time, while Euclidean distance and dot product use
the raw model vectors so their rankings remain mathematically distinct.

## Execution Instructions
```bash
python scripts/evaluate_methods.py
```

Generated outputs:
- `results/metrics.csv` (all 9 method-metric combinations)
- `results/metrics_matrix_top1.csv` (3x3 matrix)
- `results/metrics_matrix_mrr.csv` (3x3 matrix)
- `results/per_query_results.csv`
- `results/final_report.md`
- `results/final_report.html`

## 3x3 MRR Matrix
| method | cosine | euclidean | dot_product |
| --- | --- | --- | --- |
| CLIP | 0.5057 | 0.3945 | 0.5351 |
| Manual | 0.8362 | 0.7612 | 0.7652 |
| VLM | 0.6952 | 0.6908 | 0.6894 |
