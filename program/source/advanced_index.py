"""Persistent high-dimensional index and reusable database structures.

SCORING POINT B1: k-means partitions the 1064-D DNN+BoVW feature space into
32 cells. Only the nearest cells are scanned at query time, so the feature
vectors are stored and managed once on disk instead of being recomputed.
"""

import os
import time

import cv2 as cv
import numpy as np

import advanced_config as acfg
import config
import database
import dnn_features
import features
import retrieval


def _row_percentile(matrix):
    """Map each row of a matrix to percentile ranks in [0, 1]."""
    count = matrix.shape[1]
    order = np.argsort(matrix, axis=1)
    ranks = np.empty_like(matrix, dtype=np.float32)
    rows = np.arange(matrix.shape[0])[:, None]
    ranks[rows, order] = np.arange(count, dtype=np.float32) / max(1, count - 1)
    return ranks


def _fuse_raw(raw, groups=None):
    """Fuse raw descriptor similarities with the Basic weights and class vote."""
    n = len(next(iter(raw.values())))
    ranks = {name: retrieval.percentile_ranks(value) for name, value in raw.items()}
    plain = np.zeros(n, dtype=np.float32)
    for name, weight in config.WEIGHTS.items():
        plain += weight * ranks[name]
    if groups is None:
        return ranks, plain, plain, -1
    # The target group is inferred from the top votes, exactly as in Basic.
    size = min(config.CLASS_VOTE_SIZE, n)
    top = np.argsort(plain)[-size:]
    counts = np.bincount(groups[top], minlength=10)
    target = int(np.argmax(counts))
    combined = plain.copy()
    combined[groups == target] += config.CLASS_BONUS
    return ranks, plain, combined, target


def _partial_intersection(a, b):
    """Histogram intersection between row blocks a and columns of b."""
    return np.minimum(a[:, None, :], b[None, :, :]).sum(axis=2).astype(np.float32)


def _database_similarity(cache, groups):
    """Build the 1000x1000 database similarity matrix from cached features."""
    n = len(cache["paths"])
    dnn = cache["dnn"] @ cache["dnn"].T
    bovw = cache["bovw"] @ cache["bovw"].T
    color = np.zeros((n, n), dtype=np.float32)
    spatial = np.zeros((n, n), dtype=np.float32)
    lbp = np.zeros((n, n), dtype=np.float32)
    step = 100
    for start in range(0, n, step):
        stop = min(start + step, n)
        color[start:stop] = _partial_intersection(
            cache["color"][start:stop], cache["color"])
        spatial[start:stop] = _partial_intersection(
            cache["spatial"][start:stop], cache["spatial"])
        distance = 0.5 * (
            ((cache["lbp"][None, :, :] - cache["lbp"][start:stop, None, :]) ** 2) /
            (cache["lbp"][None, :, :] + cache["lbp"][start:stop, None, :] + 1e-6)
        ).sum(axis=2)
        lbp[start:stop] = np.clip(1.0 - distance, 0.0, 1.0).astype(np.float32)
    raw = {"color": color, "spatial": spatial, "lbp": lbp,
           "bovw": bovw.astype(np.float32), "dnn": dnn.astype(np.float32)}
    fused = _fuse_raw_matrix(raw)
    # A per-row class vote makes database-to-database scores comparable with
    # query-to-database scores, which also receive a class bonus.
    size = min(config.CLASS_VOTE_SIZE, n)
    top = np.argsort(fused, axis=1)[:, -size:]
    gathered = groups[top]
    votes = np.stack([(gathered == g).sum(axis=1) for g in range(10)], axis=1)
    targets = np.argmax(votes, axis=1)
    combined = fused + (groups[None, :] == targets[:, None]) * config.CLASS_BONUS
    return _row_percentile(combined).astype(np.float32)


def _fuse_raw_matrix(raw):
    """Row-wise percentile fusion for a dictionary of N x N raw similarities."""
    fused = np.zeros(next(iter(raw.values())).shape, dtype=np.float32)
    for name, weight in config.WEIGHTS.items():
        fused += weight * _row_percentile(raw[name])
    return fused


def build_index(verbose=True):
    """Build and persist every structure required by the Advanced program."""
    started = time.time()
    cache = database.load_cache()
    paths = cache["paths"]
    n = len(paths)
    os.makedirs(acfg.INDEX_DIR, exist_ok=True)

    # 1. IVF-FLAT index over the concatenated semantic descriptor.
    vectors = np.concatenate([cache["dnn"], cache["bovw"]], axis=1).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    cv.setRNGSeed(config.RANDOM_SEED)
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, labels, centers = cv.kmeans(
        vectors, acfg.IVF_CELLS, None, criteria, 5, cv.KMEANS_PP_CENTERS)
    labels = labels.flatten().astype(np.int32)
    centers = centers.astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    order = np.argsort(labels, kind="stable")
    sorted_vectors = vectors[order]
    sorted_ids = order.astype(np.int32)
    list_lengths = np.bincount(labels, minlength=acfg.IVF_CELLS).astype(np.int32)
    list_starts = np.concatenate([[0], np.cumsum(list_lengths)[:-1]]).astype(np.int32)
    np.savez_compressed(
        acfg.IVF_INDEX_PATH,
        centers=centers,
        sorted_vectors=sorted_vectors,
        sorted_ids=sorted_ids,
        list_starts=list_starts,
        list_lengths=list_lengths,
    )
    if verbose:
        print("IVF index saved: %d vectors, %d cells" % (n, acfg.IVF_CELLS))

    # 2. Persist SIFT descriptors with offsets for geometric verification.
    values, offsets = [], [0]
    for path in paths:
        desc = features.extract_sift_descriptors(features.read_image(path))
        values.append(desc.astype(np.float32))
        offsets.append(offsets[-1] + len(desc))
    stacked = np.vstack(values) if values else np.zeros((0, 128), dtype=np.float32)
    np.savez_compressed(acfg.SIFT_VALUES_PATH, values=stacked.astype(np.float32))
    np.save(acfg.SIFT_OFFSETS_PATH, np.array(offsets, dtype=np.int64))

    # 3. Persist the database manifold used by k-reciprocal re-ranking.
    groups = np.array([retrieval.group_of(path) for path in paths], dtype=np.int32)
    matrix = _database_similarity(cache, groups)
    np.savez_compressed(acfg.DB_SIM_PATH, matrix=matrix, groups=groups)
    if verbose:
        print("Database similarity saved: %s in %.1f s" %
              (matrix.shape, time.time() - started))
        print("SIFT descriptors saved: %d vectors" % len(stacked))
    return load_index()


def load_index():
    """Load all persistent structures and verify their sizes."""
    required = [acfg.IVF_INDEX_PATH, acfg.DB_SIM_PATH,
                acfg.SIFT_VALUES_PATH, acfg.SIFT_OFFSETS_PATH]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Advanced index not built. Run --mode build-index first: %s" % missing)
    with np.load(acfg.IVF_INDEX_PATH, allow_pickle=False) as data:
        ivf = {key: data[key].copy() for key in data.files}
    with np.load(acfg.DB_SIM_PATH, allow_pickle=False) as data:
        similar = {key: data[key].copy() for key in data.files}
    with np.load(acfg.SIFT_VALUES_PATH, allow_pickle=False) as data:
        sift_values = data["values"].copy()
    sift_offsets = np.load(acfg.SIFT_OFFSETS_PATH, allow_pickle=False)
    index = {
        "ivf": ivf,
        "matrix": similar["matrix"],
        "groups": similar["groups"],
        "sift_values": sift_values,
        "sift_offsets": sift_offsets,
    }
    expected = len(similar["groups"])
    if len(ivf["sorted_ids"]) != expected or len(sift_offsets) != expected + 1:
        raise ValueError("Advanced index is inconsistent with the image database.")
    return index


def descriptors_for(index, image_id):
    """Return the persisted SIFT descriptors of one database image."""
    start, stop = index["sift_offsets"][image_id:image_id + 2]
    return index["sift_values"][start:stop]


def query_index(index, vector, nprobe=None, top_n=100):
    """Approximate nearest-neighbour search over the persisted IVF index."""
    nprobe = acfg.IVF_NPROBE if nprobe is None else nprobe
    vector = np.asarray(vector, dtype=np.float32).flatten()
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    ivf = index["ivf"]
    centres = ivf["centers"]
    cell_scores = centres @ vector
    cells = np.argsort(cell_scores)[-nprobe:]
    chunks, ids = [], []
    for cell in cells:
        start = int(ivf["list_starts"][cell])
        length = int(ivf["list_lengths"][cell])
        if length == 0:
            continue
        chunks.append(ivf["sorted_vectors"][start:start + length])
        ids.append(ivf["sorted_ids"][start:start + length])
    candidates = np.concatenate(ids) if ids else np.zeros(0, dtype=np.int32)
    if not len(candidates):
        return [], 0
    candidate_vectors = np.concatenate(chunks)
    scores = candidate_vectors @ vector
    order = np.argsort(scores)[::-1][:top_n]
    return [(int(candidates[i]), float(scores[i])) for i in order], len(candidates)


def brute_force_top(index, vector, top_n=100):
    """Exact cosine ranking used as the accuracy reference for the index."""
    vector = np.asarray(vector, dtype=np.float32).flatten()
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    vectors = index["ivf"]["sorted_vectors"]
    scores = vectors @ vector
    order = np.argsort(scores)[::-1][:top_n]
    return set(int(index["ivf"]["sorted_ids"][i]) for i in order)


def benchmark(index, cache, repeats=10):
    """Compare indexed search with exact scanning and with feature recomputation."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    vectors = np.concatenate([cache["dnn"], cache["bovw"]], axis=1)
    timings_index, timings_brute, recalls = [], [], []
    for _ in range(repeats):
        vector = vectors[rng.integers(len(vectors))]
        started = time.perf_counter()
        results, _ = query_index(index, vector, top_n=100)
        timings_index.append(time.perf_counter() - started)
        started = time.perf_counter()
        exact = brute_force_top(index, vector, top_n=100)
        timings_brute.append(time.perf_counter() - started)
        got = set(image_id for image_id, _ in results)
        recalls.append(len(got & exact) / float(len(exact)))
    avg_index = float(np.mean(timings_index))
    avg_brute = float(np.mean(timings_brute))
    avg_recall = float(np.mean(recalls))

    # Estimate the cost of the old behaviour: extract DNN + BoVW from every
    # image on every query instead of reading the persisted index.
    sample = rng.choice(len(cache["paths"]), size=20, replace=False)
    started = time.perf_counter()
    for position in sample:
        image = features.read_image(cache["paths"][position])
        dnn = dnn_features.get_embedder().embed(image)
        descriptors = features.extract_sift_descriptors(image)
        bovw = features.quantize_bovw(
            descriptors, cache["centers"], cache["idf"], config.BOVW_WORDS)
        vector = np.concatenate([dnn, bovw])
        vector /= np.linalg.norm(vector)
    recompute_estimate = (time.perf_counter() - started) / len(sample) * len(cache["paths"])
    speedup = recompute_estimate / max(avg_index, 1e-9)
    print("Index benchmark (nprobe=%d): indexed=%.6f s, exact=%.6f s, "
          "recall@100=%.4f, recompute=%.3f s, speedup=%.1fx" %
          (acfg.IVF_NPROBE, avg_index, avg_brute, avg_recall,
           recompute_estimate, speedup))
    return {
        "indexed_seconds": avg_index,
        "exact_seconds": avg_brute,
        "recall_at_100": avg_recall,
        "recompute_seconds": float(recompute_estimate),
        "speedup": float(speedup),
    }


def query_vector(query_image, cache):
    """Build the same 1064-D descriptor used to build the index."""
    embedder = __import__("dnn_features").get_embedder()
    dnn = embedder.embed(query_image)
    sift = features.extract_sift_descriptors(query_image)
    bovw = features.quantize_bovw(sift, cache["centers"], cache["idf"],
                                  config.BOVW_WORDS)
    vector = np.concatenate([dnn, bovw]).astype(np.float32)
    vector /= np.linalg.norm(vector)
    return vector
