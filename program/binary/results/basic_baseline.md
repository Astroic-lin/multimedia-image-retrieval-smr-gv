# Basic - Frozen Baseline

This file records the starting point for the advanced work.
The original pixel-difference matcher in baseline.py gets 3 of 7 top-1 matches correct.
The improved core program reaches the figures below at threshold 0.9000.

## Top-1 retrieval (improved Basic program)

| Query | Best match | Correct |
| --- | --- | --- |
| beach | 159.jpg | True |
| dinosaur | 443.jpg | True |
| elephant | 588.jpg | True |
| flower | 638.jpg | True |
| horse | 730.jpg | True |
| mountain | 811.jpg | True |
| food | 913.jpg | True |

Accuracy: 7/7

## Precision and recall (improved Basic program)

| Query | Retrieved | Precision | Recall |
| --- | --- | --- | --- |
| beach | 100 | 1.0000 | 1.0000 |
| dinosaur | 100 | 1.0000 | 1.0000 |
| elephant | 100 | 1.0000 | 1.0000 |
| flower | 100 | 1.0000 | 1.0000 |
| horse | 100 | 1.0000 | 1.0000 |
| mountain | 100 | 1.0000 | 1.0000 |
| food | 100 | 1.0000 | 1.0000 |

Mean over the 4 queries the original program failed on: precision = 1.0000, recall = 1.0000
Mean over all 7 queries: precision = 1.0000, recall = 1.0000

The original 3/7 result and the improved figures above are the reference
used in advanced_metrics.md for the Basic vs Advanced comparison.
