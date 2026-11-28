# Restaurant Image Retrieval Benchmark Report

## Abstract
This report benchmarks three restaurant image retrieval methods over the same 103-image corpus and 25 benchmark queries: CLIP image embeddings, manual caption embeddings, and VLM-generated caption embeddings. We evaluate with Top-1/Top-3/Top-5 Accuracy and Mean Reciprocal Rank (MRR), then analyze category behavior, failure modes, and practical limitations.

## Introduction
The project objective is to compare multimodal and text-based retrieval quality on a restaurant-focused dataset spanning food, ambience, and dining experience intents.

## Dataset Description
- Total images: **103**
- Benchmark queries: **25**
- Query categories: **Food, Ambience, Dining Experience**
- Embedding dimensions:
  - CLIP image vectors: **512**
  - Manual caption vectors: **384**
  - VLM caption vectors: **384**

## Methodology
1. Load benchmark queries from `metadata/benchmark_queries.csv`.
2. Retrieve against each embedding index independently.
3. Evaluate all three similarity metrics: cosine, euclidean, and dot product.
4. Build transparent silver relevance sets from existing captions and query-category constraints.
5. Compute Top-1, Top-3, Top-5, and MRR per query and aggregate per method-metric pair.

![Methodology Diagram](charts/methodology_diagram.png)
*Figure: End-to-end evaluation pipeline.*

## Experimental Setup
- Runtime mode: offline-safe model loading (`local_files_only=True`)
- Similarities: cosine, euclidean, dot product
- Embedding storage: raw, unnormalized model outputs
- Metric isolation: L2 normalization is applied only inside cosine scoring; Euclidean distance and dot product use raw vectors
- Top-K reported at K = 1, 3, 5
- Query count: 25

## Results: Full Method x Similarity Table
| method | similarity_metric | top1_accuracy | top3_accuracy | top5_accuracy | mrr | top1_accuracy_pct | top3_accuracy_pct | top5_accuracy_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CLIP | cosine | 0.36 | 0.52 | 0.72 | 0.5057 | 36.0 | 52.0 | 72.0 |
| CLIP | euclidean | 0.24 | 0.48 | 0.52 | 0.3945 | 24.0 | 48.0 | 52.0 |
| CLIP | dot_product | 0.4 | 0.6 | 0.76 | 0.5351 | 40.0 | 60.0 | 76.0 |
| Manual | cosine | 0.8 | 0.84 | 0.88 | 0.8362 | 80.0 | 84.0 | 88.0 |
| Manual | euclidean | 0.72 | 0.76 | 0.84 | 0.7612 | 72.0 | 76.0 | 84.0 |
| Manual | dot_product | 0.68 | 0.8 | 0.88 | 0.7652 | 68.0 | 80.0 | 88.0 |
| VLM | cosine | 0.64 | 0.68 | 0.76 | 0.6952 | 64.0 | 68.0 | 76.0 |
| VLM | euclidean | 0.64 | 0.72 | 0.72 | 0.6908 | 64.0 | 72.0 | 72.0 |
| VLM | dot_product | 0.64 | 0.68 | 0.76 | 0.6894 | 64.0 | 68.0 | 76.0 |

## 3x3 Matrix Report (Method x Similarity)
Top-1 Accuracy Matrix:
| method | cosine | euclidean | dot_product |
| --- | --- | --- | --- |
| CLIP | 0.36 | 0.24 | 0.4 |
| Manual | 0.8 | 0.72 | 0.68 |
| VLM | 0.64 | 0.64 | 0.64 |

MRR Matrix:
| method | cosine | euclidean | dot_product |
| --- | --- | --- | --- |
| CLIP | 0.5057 | 0.3945 | 0.5351 |
| Manual | 0.8362 | 0.7612 | 0.7652 |
| VLM | 0.6952 | 0.6908 | 0.6894 |

## Discussion
- Best method (dot-product slice): **Manual**
- Weakest method (dot-product slice): **CLIP**
- Best overall method-metric combo (by MRR): **Manual + cosine** with **MRR=0.8362**
- CLIP MRR gap vs best (dot-product slice): **0.2301**
- Manual vs VLM deltas (VLM - Manual) for dot-product:
  - Top-1: **-0.0400**
  - Top-3: **-0.1200**
  - Top-5: **-0.1200**
  - MRR: **-0.0758**

Category-level behavior (dot-product):

![Category Performance Comparison](charts/category_performance_comparison.png)
*Figure: Under raw dot product, VLM leads food queries, Manual leads ambience queries, and Manual has the highest dining-experience MRR.*

| category | method | top1 | top3 | top5 | mrr |
| --- | --- | --- | --- | --- | --- |
| Ambience | CLIP | 0.0 | 0.4 | 0.8 | 0.2689 |
| Ambience | Manual | 0.6 | 0.8 | 1.0 | 0.75 |
| Ambience | VLM | 0.0 | 0.2 | 0.4 | 0.1839 |
| Dining Experience | CLIP | 0.4 | 0.6 | 0.6 | 0.4924 |
| Dining Experience | Manual | 0.4 | 0.6 | 0.6 | 0.5128 |
| Dining Experience | VLM | 0.4 | 0.4 | 0.6 | 0.4569 |
| Food | CLIP | 0.5333 | 0.6667 | 0.8 | 0.638 |
| Food | Manual | 0.8 | 0.8667 | 0.9333 | 0.8544 |
| Food | VLM | 0.9333 | 0.9333 | 0.9333 | 0.9354 |

## Failure Analysis (dot-product)
Representative failure cases (top-1 miss):
| query | category | method | first_relevant_rank | top1_path |
| --- | --- | --- | --- | --- |
| Sweet Kesari with dry fruits | Food | CLIP | 2.0 | Restaurant_food_datasets/Murugan_Idli_Shop/murugan_idli_shop_006.webp |
| Traditional decor restaurant interior | Ambience | CLIP | 2.0 | Restaurant_food_datasets/southern_spice/southern_spice_014.webp |
| Spicy Mutton Sukka | Food | CLIP | 3.0 | Restaurant_food_datasets/southern_spice/southern_spice_016.webp |
| Modern restaurant interior | Ambience | CLIP | 3.0 | Restaurant_food_datasets/Dindigul_Thalappakatti/dindigul_thalappakatti_020.webp |
| Sunday brunch buffet | Dining Experience | CLIP | 3.0 | Restaurant_food_datasets/Dindigul_Thalappakatti/dindigul_thalappakatti_017.webp |
| Mini Idli with sambar dip | Food | CLIP | 4.0 | Restaurant_food_datasets/Sangeetha_Veg_Restaurant/sangeetha_veg_restaurant_007.webp |
| Spicy Chilli Chicken | Food | CLIP | 4.0 | Restaurant_food_datasets/Sangeetha_Veg_Restaurant/sangeetha_veg_restaurant_010.webp |
| Fine dining restaurant ambiance | Ambience | CLIP | 5.0 | Restaurant_food_datasets/southern_spice/southern_spice_005.webp |
| Cozy family dining restaurant | Ambience | CLIP | 5.0 | Restaurant_food_datasets/southern_spice/southern_spice_005.webp |
| Kothu Parotta with salna | Food | CLIP | 7.0 | Restaurant_food_datasets/Murugan_Idli_Shop/murugan_idli_shop_005.webp |
| Bright well-lit dining area | Ambience | CLIP | 9.0 | Restaurant_food_datasets/Dindigul_Thalappakatti/dindigul_thalappakatti_020.webp |
| Large group family dinner | Dining Experience | CLIP | 12.0 | Restaurant_food_datasets/Absolute_Barbecues/absolute_barbecues_015.webp |

Qualitative strong examples (top-1 hit):
| query | category | method | top1_path | top1_score |
| --- | --- | --- | --- | --- |
| Tableside live grilling | Dining Experience | CLIP | Restaurant_food_datasets/Absolute_Barbecues/absolute_barbecues_001.webp | 28.842721939086918 |
| Traditional banana leaf meal | Dining Experience | CLIP | Restaurant_food_datasets/Murugan_Idli_Shop/murugan_idli_shop_002.webp | 27.3137149810791 |
| Traditional banana leaf meal | Dining Experience | Manual | Restaurant_food_datasets/southern_spice/southern_spice_007.webp | 39.044395446777344 |
| Authentic Fish Curry with rice | Food | Manual | Restaurant_food_datasets/Dindigul_Thalappakatti/dindigul_thalappakatti_012.webp | 33.128753662109375 |
| Traditional banana leaf meal | Dining Experience | VLM | Restaurant_food_datasets/southern_spice/southern_spice_007.webp | 35.861663818359375 |
| Authentic Fish Curry with rice | Food | VLM | Restaurant_food_datasets/Dindigul_Thalappakatti/dindigul_thalappakatti_012.webp | 28.66099166870117 |

## Conclusion
The benchmark now reports all 3 methods across all 3 similarity metrics (3x3), with reproducible per-query outputs and summary matrices.
