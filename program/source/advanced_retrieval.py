"""SMR-GV retrieval: Basic fusion -> manifold re-ranking -> geometric check."""

import cv2 as cv
import numpy as np

import advanced_config as acfg
import advanced_index
import advanced_rerank
import config
import features
import retrieval


def compute_advanced_similarity(
        image, cache, index, reranker=None, j_weight=None, geo_weight=None):
    """Return the final SMR-GV similarity for every database image.

    SCORING POINT A1: the k-reciprocal manifold score is fused with the Basic
    percentile score so retrieval depends on the database structure, not only
    on a single image-to-image descriptor distance.
    SCORING POINT A2: SIFT + RANSAC inlier ratios re-rank the top candidates,
    adding a geometric consistency judgement that the Basic program lacks.
    """
    j_weight = acfg.J_WEIGHT if j_weight is None else j_weight
    geo_weight = acfg.GEO_WEIGHT if geo_weight is None else geo_weight
    groups = index["groups"]

    query_features = features.extract_query_features(
        image, cache["centers"], cache["idf"])
    raw = retrieval._raw_similarities(query_features, cache)
    _, _, combined, target_group = advanced_index._fuse_raw(raw, groups)
    base = retrieval.percentile_ranks(combined)

    reranker = reranker or advanced_rerank.Reranker(index)
    manifold = reranker.manifold_scores(base)
    stage1 = (1.0 - j_weight) * base + j_weight * retrieval.percentile_ranks(manifold)

    candidate_ids = np.argsort(stage1)[::-1][:acfg.GEO_TOP_N]
    sift = features.extract_sift_descriptors(image)
    geo = advanced_rerank.geometric_scores(sift, index, candidate_ids)
    fused = (1.0 - geo_weight) * stage1 + geo_weight * geo
    final = retrieval.percentile_ranks(fused)
    return {
        "final": final,
        "base": base,
        "stage1": stage1,
        "manifold": manifold,
        "geo": geo,
        "target_group": target_group,
    }


def retrieve_advanced(image, cache, index, threshold, out_dir=None, reranker=None):
    """Threshold retrieval using the new algorithm's final similarity."""
    scores = compute_advanced_similarity(image, cache, index, reranker=reranker)
    return scores, retrieval.retrieve_by_threshold(
        scores["final"], cache["paths"], threshold, out_dir=out_dir)
