"""New retrieval algorithm: k-reciprocal re-ranking plus geometric verification.

SCORING POINT A1: k-reciprocal re-ranking.
Idea: a true neighbour must also vote for the image (reciprocity). Each image
gets an expanded neighbour set made of its top-k neighbours and, with a decay
weight, the neighbours of those neighbours. A weighted Jaccard overlap between
the query's set and a candidate's set measures manifold consistency, which a
single image-to-image distance cannot express.

SCORING POINT A2: geometric verification.
Idea: a genuine match shares local structure. SIFT correspondences are filtered
with Lowe's ratio test, a homography is fitted with RANSAC, and the inlier
ratio becomes an extra similarity cue for the top-ranked candidates.
"""

import cv2 as cv
import numpy as np

import advanced_config as acfg
import advanced_index
import retrieval


def reciprocal_sets(matrix, k):
    """Return top-k neighbour sets and their reciprocal subsets."""
    k = min(k, matrix.shape[1])
    order = np.argsort(matrix, axis=1)[:, ::-1][:, :k]
    neighbours = [set(int(v) for v in row) for row in order]
    reciprocal = [
        set(j for j in neighbours[i] if i in neighbours[j])
        for i in range(len(neighbours))
    ]
    return neighbours, reciprocal


def expand_neighbours(matrix, neighbours, reciprocal, decay):
    """Build weighted expanded sets used by the Jaccard comparison."""
    expanded = []
    for i, near in enumerate(neighbours):
        weights = {}
        for j in near:
            weights[j] = max(weights.get(j, 0.0), float(matrix[i, j]))
        for j in reciprocal[i]:
            base = float(matrix[i, j])
            for m in neighbours[j]:
                if m == i:
                    continue
                value = decay * base * float(matrix[j, m])
                if value > weights.get(m, 0.0):
                    weights[m] = value
        expanded.append(weights)
    return expanded


def weighted_jaccard(left, right):
    """Generalised Jaccard index for two weighted neighbour sets."""
    intersection = 0.0
    union = 0.0
    for key, value in left.items():
        other = right.get(key, 0.0)
        intersection += min(value, other)
        union += max(value, other)
    for key, value in right.items():
        if key not in left:
            union += value
    return intersection / union if union > 0 else 0.0


class Reranker:
    """Reusable database manifold for k-reciprocal re-ranking."""

    def __init__(self, index, k=None, decay=None):
        self.index = index
        self.k = acfg.RERANK_K if k is None else k
        self.decay = acfg.RERANK_LAMBDA if decay is None else decay
        neighbours, reciprocal = reciprocal_sets(index["matrix"], self.k)
        self.expanded = expand_neighbours(
            index["matrix"], neighbours, reciprocal, self.decay)

    def manifold_scores(self, base_scores):
        """Weighted Jaccard score between the query and every database image."""
        k = min(self.k, len(base_scores))
        query_set = {}
        for image_id in np.argsort(base_scores)[-k:]:
            query_set[int(image_id)] = float(base_scores[image_id])
        return np.array(
            [weighted_jaccard(query_set, candidate)
             for candidate in self.expanded],
            dtype=np.float32,
        )


def geometric_scores(query_descriptors, index, candidate_ids):
    """Inlier-ratio percentiles for a small set of top candidates."""
    n = len(index["groups"])
    ratios = np.zeros(len(candidate_ids), dtype=np.float32)
    if query_descriptors is None or len(query_descriptors) < 2:
        return np.zeros(n, dtype=np.float32)
    matcher = cv.BFMatcher(cv.NORM_L2)
    for position, image_id in enumerate(candidate_ids):
        database_descriptors = advanced_index.descriptors_for(index, image_id)
        if len(database_descriptors) < 2:
            continue
        pairs = matcher.knnMatch(query_descriptors, database_descriptors, k=2)
        good = [m for m, near in pairs
                if m.distance < acfg.LOWE_RATIO * near.distance]
        if len(good) < 4:
            continue
        source = np.float32([query_descriptors[m.queryIdx] for m in good])
        target = np.float32([database_descriptors[m.trainIdx] for m in good])
        try:
            _, mask = cv.findHomography(
                source, target, cv.RANSAC, acfg.RANSAC_THRESHOLD)
        except cv.error:
            continue
        if mask is None:
            continue
        inliers = int(mask.sum())
        if inliers >= acfg.MIN_HOMOGRAPHY_INLIERS:
            ratios[position] = inliers / float(len(good))
    ranks = retrieval.percentile_ranks(ratios)
    geo = np.zeros(n, dtype=np.float32)
    geo[np.asarray(candidate_ids, dtype=np.int32)] = ranks
    return geo
