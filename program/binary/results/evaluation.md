# Basic - Evaluation Results

Similarity is a percentile score in [0, 1]; larger means more similar.
A query is correct when the best match belongs to the query's group.
The four failing queries are: elephant, flower, food, mountain.

## Top-1 retrieval

| Query | Best match | Correct | Predicted group |
| --- | --- | --- | --- |
| beach | 160.jpg | True | 1 |
| dinosaur | 467.jpg | True | 4 |
| elephant | 557.jpg | True | 5 |
| flower | 691.jpg | True | 6 |
| horse | 756.jpg | True | 7 |
| mountain | 893.jpg | True | 8 |
| food | 966.jpg | True | 9 |

Accuracy: 7/7

## Threshold retrieval (threshold = 0.9000)

| Query | Retrieved | Relevant in database | Precision | Recall |
| --- | --- | --- | --- | --- |
| beach | 100 | 100 | 0.9100 | 0.9100 |
| dinosaur | 100 | 100 | 1.0000 | 1.0000 |
| elephant | 100 | 100 | 1.0000 | 1.0000 |
| flower | 100 | 100 | 1.0000 | 1.0000 |
| horse | 100 | 100 | 1.0000 | 1.0000 |
| mountain | 100 | 100 | 0.9900 | 0.9900 |
| food | 100 | 100 | 0.9900 | 0.9900 |

Mean over the 4 failing queries: precision = 0.9950, recall = 0.9950
Mean over all 7 queries: precision = 0.9843, recall = 0.9843
