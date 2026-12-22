"""Pretrained MobileNetV2 image embeddings through the OpenCV DNN module."""

import cv2 as cv
import numpy as np

import config

_embedder = None


class DNNEmbedder:
    """Produce an ImageNet class-probability descriptor for one image."""

    def __init__(self, model_path):
        self.net = cv.dnn.readNet(model_path)
        self.net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def embed(self, image):
        """Return an L2-normalised sqrt-probability vector for the image."""
        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        rgb = cv.resize(rgb, (256, 256), interpolation=cv.INTER_AREA)
        crop = rgb[16:240, 16:240]
        blob = (crop.astype(np.float32) / 255.0 - self.mean) / self.std
        blob = blob.transpose(2, 0, 1)[np.newaxis, :, :, :].astype(np.float32)
        self.net.setInput(blob)
        logits = self.net.forward().flatten()
        shifted = logits - logits.max()
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum()
        # Square root makes the cosine measure behave like Hellinger affinity.
        vector = np.sqrt(probabilities).astype(np.float32)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
        return vector


def get_embedder():
    """Lazily create one shared embedder for the whole process."""
    global _embedder
    if _embedder is None:
        _embedder = DNNEmbedder(config.MODEL_PATH)
    return _embedder
