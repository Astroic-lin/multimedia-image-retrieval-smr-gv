"""Reference implementations copied from the supplied demo program.

These functions are kept only to document and reproduce the original naive
behaviour. They are not used by the improved retrieval pipeline.
"""

import cv2 as cv


def compare_imgs(img1, img2):
    """Return the raw pixel-by-pixel difference used by the original demo."""
    img2 = cv.resize(img2, (img1.shape[1], img1.shape[0]))
    diff = cv.absdiff(img1, img2)
    return diff.sum()


def compare_imgs_hist(img1, img2, num_bins=10):
    """Return the coarse 10-bin histogram difference used by the demo."""
    width, height = img1.shape[1], img1.shape[0]
    img2 = cv.resize(img2, (width, height))
    hist1 = cv.calcHist([img1], [0], None, [num_bins], [0, 255])
    hist2 = cv.calcHist([img2], [0], None, [num_bins], [0, 255])
    total = 0.0
    for i in range(num_bins):
        total += abs(hist1[i] - hist2[i])
    return total / float(width * height)
