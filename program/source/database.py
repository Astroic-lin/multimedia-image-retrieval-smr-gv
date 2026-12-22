"""Database enumeration and persistent feature cache."""

import glob
import os

import cv2 as cv
import numpy as np

import config
import dnn_features
import features


def list_database_images():
    """Return all database images ordered by their numeric file name."""
    pattern = os.path.join(config.DATABASE_DIR, "*.jpg")
    paths = glob.glob(pattern)
    return sorted(paths, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))


def build_cache():
    """Extract features for all 1,000 images and save them once."""
    paths = list_database_images()
    print("Building feature cache for %d images ..." % len(paths))
    color, spatial, lbp, descriptors, dnn = [], [], [], [], []
    for index, path in enumerate(paths):
        image = features.read_image(path)
        color.append(features.extract_color(image))
        spatial.append(features.extract_spatial(image))
        lbp.append(features.extract_lbp(image))
        descriptors.append(features.extract_sift_descriptors(image))
        dnn.append(dnn_features.get_embedder().embed(image))
        if (index + 1) % 200 == 0:
            print("  processed %d images" % (index + 1))

    # SCORING POINT 1: local SIFT descriptors are compressed into a visual
    # vocabulary so category identity survives changes in viewpoint/background.
    centers = features.build_visual_words(descriptors, config.BOVW_WORDS)
    num_words = config.BOVW_WORDS
    counts = np.zeros((len(paths), num_words), dtype=np.float32)
    for index, desc in enumerate(descriptors):
        if len(desc) == 0:
            continue
        distances = np.linalg.norm(
            desc[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2
        )
        words = np.argmin(distances, axis=1)
        counts[index] = np.bincount(words, minlength=num_words)

    document_frequency = (counts > 0).sum(axis=0)
    idf = np.log((1.0 + len(paths)) / (1.0 + document_frequency)) + 1.0
    bovw = counts * idf
    norms = np.linalg.norm(bovw, axis=1, keepdims=True)
    bovw = np.divide(bovw, norms, out=np.zeros_like(bovw), where=norms > 0)

    os.makedirs(config.CACHE_DIR, exist_ok=True)
    np.savez_compressed(
        config.CACHE_PATH,
        paths=np.array(paths, dtype=np.str_),
        color=np.array(color, dtype=np.float32),
        spatial=np.array(spatial, dtype=np.float32),
        lbp=np.array(lbp, dtype=np.float32),
        bovw=bovw.astype(np.float32),
        dnn=np.array(dnn, dtype=np.float32),
        centers=centers,
        idf=idf.astype(np.float32),
    )
    print("Feature cache saved to %s" % config.CACHE_PATH)


def load_cache():
    """Load the cache and verify that it covers the whole database."""
    if not os.path.exists(config.CACHE_PATH):
        raise FileNotFoundError(
            "Feature cache not found. Run with --mode build-cache first."
        )
    with np.load(config.CACHE_PATH, allow_pickle=False) as data:
        cache = {key: data[key].copy() for key in data.files}
    expected = len(list_database_images())
    if len(cache["paths"]) != expected:
        raise ValueError(
            "Cache has %d images but the database has %d."
            % (len(cache["paths"]), expected)
        )
    return cache
