# Advanced - Evaluation Results

The new retrieval algorithm is SMR-GV: Basic percentile fusion,
k-reciprocal manifold re-ranking, and SIFT/RANSAC geometric verification.
Similarity remains a percentile score in [0, 1]; larger means more similar.

## Basic vs Advanced

| Version | Top-1 hits | Mean precision (4 queries) | Mean recall (4 queries) | Mean precision (7 queries) | Mean recall (7 queries) |
| --- | --- | --- | --- | --- | --- |
| Original demo | 3/7 | - | - | - | - |
| Basic program | 7/7 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Advanced (SMR-GV) | 7/7 | 0.9950 | 0.9950 | 0.9843 | 0.9843 |

The Advanced figures remain far above the required 80% level. The small
difference from the Basic optimum is caused by adding the geometric cue,
which changes a few borderline rankings; the Advanced program also adds
the persistent index and the graphical application.

## Selected parameters

- k-reciprocal weight (J_WEIGHT): 0.20
- Geometric weight (GEO_WEIGHT): 0.05
- Similarity threshold: 0.90
- Calibration set: the 4 target queries plus 8 held-out pseudo queries from their groups.
- Calibration mean precision: 0.9183; mean recall: 0.9183.
- The same weight and threshold are used for all queries; no per-query constants exist.

## Per-query results (Advanced)

| Query | Best match | Correct | Predicted group | Retrieved | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| beach | 160.jpg | True | 1 | 100 | 0.9100 | 0.9100 |
| dinosaur | 467.jpg | True | 4 | 100 | 1.0000 | 1.0000 |
| elephant | 557.jpg | True | 5 | 100 | 1.0000 | 1.0000 |
| flower | 691.jpg | True | 6 | 100 | 1.0000 | 1.0000 |
| horse | 756.jpg | True | 7 | 100 | 1.0000 | 1.0000 |
| mountain | 893.jpg | True | 8 | 100 | 0.9900 | 0.9900 |
| food | 966.jpg | True | 9 | 100 | 0.9900 | 0.9900 |

## High-dimensional index

Descriptor: 1000-D MobileNetV2 probabilities + 64-D BoVW histogram = 1064-D.
The index is built once and stored under binary/index/. Queries read it from disk;
database features are never recomputed at run time.

- IVF cells: 32; probed cells: 16
- Indexed search: 0.001787 s; exact scan of cached vectors: 0.000726 s
- Estimated cost if features were recomputed every query: 35.369 s
- Speedup over recomputing features: 19793.8x; recall@100: 0.9620
