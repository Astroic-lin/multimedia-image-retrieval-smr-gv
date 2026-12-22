"""Accuracy, precision and recall evaluation for the four scored tasks."""

import os

import cv2 as cv
import numpy as np

import config
import features
import retrieval


def query_image(name):
    """Load one of the seven supplied test images."""
    path = os.path.join(config.QUERY_DIR, name + ".jpg")
    return features.read_image(path)


def evaluate_top1(cache, query_names=None, verbose=True):
    """SCORING POINT 1: count correct best matches among the test images."""
    query_names = query_names or list(config.QUERY_GROUPS)
    rows = []
    for name in query_names:
        image = query_image(name)
        scores = retrieval.compute_similarity(image, cache)
        ranked = retrieval.rank_results(scores["final"], cache["paths"], limit=5)
        best_path = ranked[0][0]
        correct = retrieval.group_of(best_path) == config.QUERY_GROUPS[name]
        rows.append({
            "query": name,
            "top1": os.path.basename(best_path),
            "top1_path": best_path,
            "correct": correct,
            "top5": [os.path.basename(path) for path, _ in ranked],
            "predicted_group": scores["target_group"],
        })
        if verbose:
            print("  %-9s top1=%-9s correct=%-5s group=%d" %
                  (name, os.path.basename(best_path), correct,
                   scores["target_group"]))
    hits = sum(row["correct"] for row in rows)
    if verbose:
        print("Top-1 accuracy: %d/%d" % (hits, len(rows)))
    return rows, hits


def evaluate_threshold(cache, threshold, query_names=None, out_root=None):
    """SCORING POINTS 3-4: precision and recall for threshold retrieval."""
    query_names = query_names or list(config.QUERY_GROUPS)
    rows = []
    for name in query_names:
        image = query_image(name)
        scores = retrieval.compute_similarity(image, cache)
        out_dir = None
        if out_root is not None:
            out_dir = os.path.join(out_root, name)
        results = retrieval.retrieve_by_threshold(
            scores["final"], cache["paths"], threshold, out_dir=out_dir
        )
        relevant_group = config.QUERY_GROUPS[name]
        relevant_count = int(
            sum(retrieval.group_of(path) == relevant_group for path in cache["paths"])
        )
        true_positive = sum(
            retrieval.group_of(path) == relevant_group for path, _ in results
        )
        precision = true_positive / len(results) if results else 0.0
        recall = true_positive / relevant_count if relevant_count else 0.0
        rows.append({
            "query": name,
            "retrieved": len(results),
            "relevant": relevant_count,
            "precision": precision,
            "recall": recall,
            "predicted_group": scores["target_group"],
        })
    return rows


def means(rows, names):
    """Return mean precision and recall for the requested subset."""
    selected = [row for row in rows if row["query"] in names]
    if not selected:
        return 0.0, 0.0
    return (
        float(np.mean([row["precision"] for row in selected])),
        float(np.mean([row["recall"] for row in selected])),
    )


def write_markdown_report(top1_rows, metric_rows, threshold, path):
    """Write a short English report with all measured results."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = [
        "# Basic - Evaluation Results",
        "",
        "Similarity is a percentile score in [0, 1]; larger means more similar.",
        "A query is correct when the best match belongs to the query's group.",
        "The four failing queries are: %s." % ", ".join(config.FAILED_QUERIES),
        "",
        "## Top-1 retrieval",
        "",
        "| Query | Best match | Correct | Predicted group |",
        "| --- | --- | --- | --- |",
    ]
    for row in top1_rows:
        lines.append("| %s | %s | %s | %d |" %
                     (row["query"], row["top1"], row["correct"],
                      row["predicted_group"]))
    lines += [
        "",
        "Accuracy: %d/%d" %
        (sum(row["correct"] for row in top1_rows), len(top1_rows)),
        "",
        "## Threshold retrieval (threshold = %.4f)" % threshold,
        "",
        "| Query | Retrieved | Relevant in database | Precision | Recall |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in metric_rows:
        lines.append("| %s | %d | %d | %.4f | %.4f |" %
                     (row["query"], row["retrieved"], row["relevant"],
                      row["precision"], row["recall"]))
    failed_p, failed_r = means(metric_rows, config.FAILED_QUERIES)
    all_p, all_r = means(metric_rows, config.QUERY_GROUPS)
    lines += [
        "",
        "Mean over the 4 failing queries: precision = %.4f, recall = %.4f" %
        (failed_p, failed_r),
        "Mean over all 7 queries: precision = %.4f, recall = %.4f" %
        (all_p, all_r),
        "",
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
