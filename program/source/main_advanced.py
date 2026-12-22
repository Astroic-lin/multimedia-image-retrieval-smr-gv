"""Command line entry point for the advanced image retrieval application."""

import argparse
import os
import sys

import numpy as np

import advanced_config as acfg
import advanced_evaluation as aeval
import advanced_index
import advanced_rerank
import advanced_retrieval
import config
import database
import evaluation
import retrieval


def _unique_output_dir(name, threshold):
    """Create a fresh result folder so earlier runs are never overwritten."""
    base = os.path.join(config.RESULTS_DIR,
                        "%s_advanced_threshold_%.4f" % (name, threshold))
    candidate = base
    suffix = 1
    while os.path.exists(candidate):
        candidate = "%s_%d" % (base, suffix)
        suffix += 1
    return candidate


def _compute_rows(cache, index, threshold, names, reranker, out_root=None):
    """Run SMR-GV for the selected queries and return metric rows."""
    rows = []
    for name in names:
        image = evaluation.query_image(name)
        scores = advanced_retrieval.compute_advanced_similarity(
            image, cache, index, reranker=reranker,
            j_weight=acfg.J_WEIGHT, geo_weight=acfg.GEO_WEIGHT)
        ranked = retrieval.rank_results(scores["final"], cache["paths"])
        selected = [(path, score) for path, score in ranked if score > threshold]
        out_dir = None
        if out_root is not None:
            out_dir = os.path.join(out_root, "advanced_" + name)
        results = retrieval.retrieve_by_threshold(
            scores["final"], cache["paths"], threshold, out_dir=out_dir)
        group = config.QUERY_GROUPS[name]
        true_positive = sum(retrieval.group_of(path) == group
                            for path, _ in results)
        rows.append({
            "query": name,
            "top1": os.path.basename(ranked[0][0]) if ranked else "none",
            "top1_path": ranked[0][0] if ranked else "",
            "top1_correct": bool(ranked and retrieval.group_of(ranked[0][0]) == group),
            "correct": bool(ranked and retrieval.group_of(ranked[0][0]) == group),
            "predicted_group": scores["target_group"],
            "retrieved": len(results),
            "relevant": 100,
            "precision": true_positive / len(results) if results else 0.0,
            "recall": true_positive / 100.0,
            "results": results,
        })
    return rows


def _print_summary(rows, threshold):
    """Print result lists, precision and recall for the executable."""
    for row in rows:
        print("Retrieved images for %s (threshold %.4f):" %
              (row["query"], threshold))
        for rank, (path, score) in enumerate(row["results"][:20], start=1):
            print("  %3d  %s  similarity=%.6f" % (rank, path, score))
        if len(row["results"]) > 20:
            print("  ... %d more images saved in the result folder" %
                  (len(row["results"]) - 20))
        print("  precision=%.4f recall=%.4f" %
              (row["precision"], row["recall"]))
    failed_p, failed_r = evaluation.means(rows, config.FAILED_QUERIES)
    all_p, all_r = evaluation.means(rows, config.QUERY_GROUPS)
    print("Mean precision on 4 failing queries: %.4f" % failed_p)
    print("Mean recall on 4 failing queries:    %.4f" % failed_r)
    print("Mean precision on all 7 queries:     %.4f" % all_p)
    print("Mean recall on all 7 queries:        %.4f" % all_r)


def run_console_report(cache, index, threshold, save_results=True):
    """Full headless run used by the executable and by automated testing."""
    reranker = advanced_rerank.Reranker(index)
    rows = _compute_rows(
        cache, index, threshold, list(config.QUERY_GROUPS), reranker,
        out_root=config.RESULTS_DIR if save_results else None)
    print("Top-1 accuracy: %d/%d" %
          (sum(row["correct"] for row in rows), len(rows)))
    _print_summary(rows, threshold)
    report = acfg.EVALUATION_PATH
    evaluation.write_markdown_report(rows, rows, threshold, report)
    print("Report written to %s" % report)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Advanced image retrieval application")
    parser.add_argument("--mode", default="demo",
                        choices=["demo", "build-index", "benchmark", "top1",
                                 "retrieve", "evaluate", "gui", "gui-selftest"])
    parser.add_argument("--query", help="one of: %s" % ", ".join(config.QUERY_GROUPS))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--threshold", type=float, default=acfg.DEFAULT_THRESHOLD)
    parser.add_argument("--out", help="output folder for threshold retrieval")
    parser.add_argument("--no-gui", action="store_true",
                        help="run the console report without opening the GUI")
    args = parser.parse_args()

    if args.mode == "build-index":
        advanced_index.build_index()
        return
    if not os.path.exists(acfg.IVF_INDEX_PATH):
        advanced_index.build_index()

    if args.mode == "gui-selftest":
        import advanced_ui
        advanced_ui.launch(selftest=True)
        print("GUI self-test passed")
        return
    if args.mode == "gui":
        import advanced_ui
        advanced_ui.launch()
        return

    cache = database.load_cache()
    index = advanced_index.load_index()

    if args.mode == "benchmark":
        advanced_index.benchmark(index, cache)
        return

    if args.mode == "demo":
        run_console_report(cache, index, args.threshold)
        if not args.no_gui:
            import advanced_ui
            advanced_ui.launch(cache=cache, index=index)
        return

    reranker = advanced_rerank.Reranker(index)
    if args.mode == "top1":
        names = [args.query] if args.query else list(config.QUERY_GROUPS)
        rows = _compute_rows(cache, index, 1.0, names, reranker)
        for row in rows:
            print("  %-9s top1=%-9s correct=%-5s group=%d" %
                  (row["query"], row["top1"], row["top1_correct"],
                   row["predicted_group"]))
        print("Top-1 accuracy: %d/%d" %
              (sum(row["correct"] for row in rows), len(rows)))
    elif args.mode == "retrieve":
        name = args.query or "beach"
        out_dir = args.out or _unique_output_dir(name, args.threshold)
        rows = _compute_rows(cache, index, args.threshold, [name], reranker)
        row = rows[0]
        results = retrieval.retrieve_by_threshold(
            np.array([score for _, score in row["results"]], dtype=np.float32),
            [path for path, _ in row["results"]], -1.0, out_dir=out_dir)
        print("Retrieved %d images for %s (threshold %.4f)" %
              (len(results), name, args.threshold))
        print("Output folder: %s" % out_dir)
        for rank, (path, score) in enumerate(results, start=1):
            print("%4d  %s  similarity=%.6f" % (rank, path, score))
    elif args.mode == "evaluate":
        rows = _compute_rows(cache, index, args.threshold,
                             list(config.QUERY_GROUPS), reranker)
        print("Evaluation at threshold %.4f" % args.threshold)
        print("%-10s %10s %10s %10s" %
              ("query", "retrieved", "precision", "recall"))
        for row in rows:
            print("%-10s %10d %10.4f %10.4f" %
                  (row["query"], row["retrieved"],
                   row["precision"], row["recall"]))
        failed_p, failed_r = evaluation.means(rows, config.FAILED_QUERIES)
        all_p, all_r = evaluation.means(rows, config.QUERY_GROUPS)
        print("Mean precision on 4 failing queries: %.4f" % failed_p)
        print("Mean recall on 4 failing queries:    %.4f" % failed_r)
        print("Mean precision on all 7 queries:     %.4f" % all_p)
        print("Mean recall on all 7 queries:        %.4f" % all_r)
        evaluation.write_markdown_report(
            rows, rows, args.threshold, acfg.EVALUATION_PATH)

    # A human double-click keeps the console open; automated runs do not pause.
    if getattr(sys, "frozen", False) and sys.stdin is not None and sys.stdin.isatty():
        try:
            input("Press Enter to exit ...")
        except EOFError:
            pass


if __name__ == "__main__":
    main()
