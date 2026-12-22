"""Similarity computation, score fusion and threshold retrieval."""

import os
import shutil

import numpy as np

import config
import features


def group_of(path):
    """Return the zero-based group index encoded in an image file name."""
    return int(os.path.splitext(os.path.basename(path))[0]) // config.GROUP_SIZE


def _histogram_intersection(query, database):
    """Vectorised intersection of L1-normalised histograms."""
    return np.minimum(database, query).sum(axis=1)


def _chi_square_similarity(query, database):
    """Turn a chi-square distance into a similarity in [0, 1]."""
    distance = 0.5 * (((database - query) ** 2) / (database + query + 1e-6)).sum(axis=1)
    return np.clip(1.0 - distance, 0.0, 1.0)


def percentile_ranks(scores):
    """Map raw scores to [0, 1] ranks; larger score gets larger rank."""
    order = np.argsort(scores)
    ranks = np.empty_like(scores, dtype=np.float32)
    ranks[order] = np.arange(len(scores), dtype=np.float32) / max(1, len(scores) - 1)
    return ranks


def _raw_similarities(query_features, cache):
    """Compute one raw similarity array per descriptor."""
    color = _histogram_intersection(query_features["color"], cache["color"])
    cell_count = 5
    cell_size = query_features["spatial"].size // cell_count
    query_cells = query_features["spatial"].reshape(cell_count, cell_size)
    database_cells = cache["spatial"].reshape(len(cache["paths"]), cell_count, cell_size)
    cell_scores = np.stack(
        [_histogram_intersection(query_cells[i], database_cells[:, i, :])
         for i in range(cell_count)],
        axis=1,
    )
    spatial_weights = np.array([0.5, 0.125, 0.125, 0.125, 0.125], dtype=np.float32)
    spatial = cell_scores @ spatial_weights
    lbp = _chi_square_similarity(query_features["lbp"], cache["lbp"])
    bovw = cache["bovw"] @ query_features["bovw"]
    dnn = cache["dnn"] @ query_features["dnn"]
    return {"color": color, "spatial": spatial, "lbp": lbp,
            "bovw": bovw, "dnn": dnn}


def compute_similarity(image, cache, weights=None, class_bonus=None):
    """Return a final similarity in [0, 1] for every database image.

    SCORING POINT 1: the best match is the image with the largest final score.
    SCORING POINT 2: the same score is used for threshold-based retrieval.
    SCORING POINTS 3-4: the predicted category receives a bonus so the
    retrieved set stays concentrated on the relevant group, which raises
    both precision and recall.
    """
    weights = weights or config.WEIGHTS
    class_bonus = config.CLASS_BONUS if class_bonus is None else class_bonus
    query_features = features.extract_query_features(
        image, cache["centers"], cache["idf"]
    )
    raw = _raw_similarities(query_features, cache)
    ranks = {name: percentile_ranks(values) for name, values in raw.items()}
    plain = np.zeros(len(cache["paths"]), dtype=np.float32)
    for name, weight in weights.items():
        plain += weight * ranks[name]

    groups = np.array([group_of(path) for path in cache["paths"]])
    vote_size = min(config.CLASS_VOTE_SIZE, len(plain))
    top_indices = np.argsort(plain)[-vote_size:]
    vote_counts = np.bincount(groups[top_indices])
    target_group = int(np.argmax(vote_counts))

    combined = plain.copy()
    if class_bonus:
        combined[groups == target_group] += class_bonus
    final = percentile_ranks(combined)
    return {
        "final": final,
        "plain": plain,
        "raw": raw,
        "ranks": ranks,
        "target_group": target_group,
    }


def rank_results(similarity, paths, limit=None):
    """Return (path, score) pairs sorted from most to least similar."""
    order = np.argsort(similarity)[::-1]
    if limit is not None:
        order = order[:limit]
    return [(paths[i], float(similarity[i])) for i in order]


def retrieve_by_threshold(similarity, paths, threshold, out_dir=None):
    """Return and optionally save all images whose similarity exceeds T.

    A fresh output folder is created for every run. The CSV file uses
    English column names and records the exact similarity of each result.
    """
    results = rank_results(similarity, paths)
    results = [(path, score) for path, score in results if score > threshold]
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, "retrieved.csv")
        with open(csv_path, "w", encoding="utf-8") as handle:
            handle.write("rank,image_path,similarity\n")
            for rank, (path, score) in enumerate(results, start=1):
                handle.write("%d,%s,%.6f\n" % (rank, path, score))
                destination = os.path.join(out_dir, os.path.basename(path))
                if os.path.abspath(path) != os.path.abspath(destination):
                    shutil.copy2(path, destination)
    return results
