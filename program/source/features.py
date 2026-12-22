"""Feature extraction helpers. Only NumPy and OpenCV are used."""

import cv2 as cv
import numpy as np
import config
import dnn_features


def read_image(path):
    """Load an image and fail loudly if the file is missing or unreadable."""
    image = cv.imread(path)
    if image is None:
        raise ValueError("Cannot read image: %s" % path)
    return image


def _normalized_hist(channel_pairs, bins, ranges):
    """Compute a histogram and normalise it to unit sum."""
    hist = cv.calcHist(channel_pairs, list(range(len(bins))), None, bins, ranges)
    hist = hist.astype(np.float32).flatten()
    cv.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv.NORM_L1)
    return hist


def extract_color(image):
    """Global HSV colour signature: a joint H-S histogram plus a V histogram."""
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    hs = _normalized_hist(
        [hsv[:, :, 0], hsv[:, :, 1]],
        [config.COLOR_H_BINS, config.COLOR_S_BINS],
        [0, 180, 0, 256],
    )
    v = _normalized_hist(
        [hsv[:, :, 2]], [config.COLOR_V_BINS], [0, 256]
    )
    return np.concatenate([hs, v]).astype(np.float32)


def extract_spatial(image):
    """Colour layout at two resolutions: one block and a 2x2 grid."""
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    blocks = [hsv]
    for row in range(2):
        for col in range(2):
            blocks.append(
                hsv[row * height // 2:(row + 1) * height // 2,
                    col * width // 2:(col + 1) * width // 2]
            )
    parts = []
    for block in blocks:
        hs = _normalized_hist(
            [block[:, :, 0], block[:, :, 1]],
            [config.SPATIAL_H_BINS, config.SPATIAL_S_BINS],
            [0, 180, 0, 256],
        )
        parts.append(hs)
    return np.concatenate(parts).astype(np.float32)


def _uniform_lbp(gray):
    """Rotation-invariant uniform LBP labels, with label 9 for non-uniform."""
    padded = cv.copyMakeBorder(gray, 1, 1, 1, 1, cv.BORDER_REFLECT)
    neighbours = []
    for dy, dx in [(-1, 1), (-1, 0), (-1, -1), (0, -1),
                   (1, -1), (1, 0), (1, 1), (0, 1)]:
        neighbours.append(
            padded[1 + dy:1 + dy + gray.shape[0],
                   1 + dx:1 + dx + gray.shape[1]] >= gray
        )
    codes = np.zeros(gray.shape, dtype=np.uint8)
    for index, mask in enumerate(neighbours):
        codes |= mask.astype(np.uint8) << (7 - index)
    bits = [((codes >> shift) & 1).astype(np.int16) for shift in range(8)]
    transitions = np.zeros(gray.shape, dtype=np.int16)
    for index in range(8):
        transitions += np.abs(bits[index] - bits[(index + 1) % 8])
    ones = sum(bits)
    labels = np.where(transitions <= 2, ones, 9).astype(np.uint8)
    return labels


def extract_lbp(image):
    """Texture signature: normalised histogram of uniform LBP labels."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    labels = _uniform_lbp(gray)
    hist = np.bincount(labels.flatten(), minlength=10).astype(np.float32)
    cv.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv.NORM_L1)
    return hist


def extract_sift_descriptors(image):
    """Return up to SIFT_MAX_FEATURES descriptors for one image."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    sift = cv.SIFT_create(nfeatures=config.SIFT_MAX_FEATURES)
    _, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
        return np.zeros((0, 128), dtype=np.float32)
    return descriptors.astype(np.float32)


def build_visual_words(all_descriptors, num_words):
    """Fit a deterministic k-means vocabulary on a subsample of descriptors."""
    stacked = np.vstack(all_descriptors)
    rng = np.random.default_rng(config.RANDOM_SEED)
    if len(stacked) > config.KMEANS_SAMPLE_SIZE:
        choice = rng.choice(len(stacked), config.KMEANS_SAMPLE_SIZE, replace=False)
        sample = stacked[choice]
    else:
        sample = stacked
    cv.setRNGSeed(config.RANDOM_SEED)
    criteria = (
        cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER,
        config.KMEANS_ITERATIONS,
        0.5,
    )
    _, _, centers = cv.kmeans(
        sample, num_words, None, criteria, 3, cv.KMEANS_PP_CENTERS
    )
    return centers.astype(np.float32)


def quantize_bovw(descriptors, centers, idf, num_words):
    """Turn local descriptors into an L2-normalised TF-IDF word histogram."""
    if len(descriptors) == 0:
        return np.zeros(num_words, dtype=np.float32)
    distances = np.linalg.norm(
        descriptors[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2
    )
    words = np.argmin(distances, axis=1)
    counts = np.bincount(words, minlength=num_words).astype(np.float32)
    vector = counts * idf
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector /= norm
    return vector.astype(np.float32)


def extract_query_features(image, centers, idf):
    """Build every descriptor needed to score one query image."""
    return {
        "color": extract_color(image),
        "spatial": extract_spatial(image),
        "lbp": extract_lbp(image),
        "bovw": quantize_bovw(
            extract_sift_descriptors(image), centers, idf, config.BOVW_WORDS
        ),
        "dnn": dnn_features.get_embedder().embed(image),
    }
