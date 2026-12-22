"""Command line interface for the core image retrieval program."""

import argparse
import os
import sys

import cv2 as cv

import config
import database
import evaluation
import retrieval


def _unique_output_dir(name, threshold):
    """Create a new result folder without overwriting an earlier run."""
    base = os.path.join(
        config.RESULTS_DIR, "%s_threshold_%.4f" % (name, threshold)
    )
    candidate = base
    suffix = 1
    while os.path.exists(candidate):
        candidate = "%s_%d" % (base, suffix)
        suffix += 1
    return candidate


def _show_result(query_name, result_path):
    """Optional visual check; the default run stays completely headless."""
    query = evaluation.query_image(query_name)
    result = cv.imread(result_path)
    cv.imshow("Query: %s" % query_name, query)
    cv.imshow("Best match", result)
    cv.waitKey(0)
    cv.destroyAllWindows()


def run_top1(cache, args):
    names = None
    if args.query and not args.all:
        names = [args.query]
    rows, hits = evaluation.evaluate_top1(cache, names)
    if args.show and len(rows) == 1:
        _show_result(rows[0]["query"], rows[0]["top1_path"])
    return rows, hits


def run_retrieve(cache, args):
    name = args.query or "beach"
    image = evaluation.query_image(name)
    scores = retrieval.compute_similarity(image, cache)
    out_dir = args.out or _unique_output_dir(name, args.threshold)
    results = retrieval.retrieve_by_threshold(
        scores["final"], cache["paths"], args.threshold, out_dir=out_dir
    )
    # SCORING POINT 2: the user gets the full list and a folder of images.
    print("Retrieved %d images for %s (threshold %.4f)" %
          (len(results), name, args.threshold))
    print("Output folder: %s" % out_dir)
    for rank, (path, score) in enumerate(results, start=1):
        print("%4d  %s  similarity=%.6f" % (rank, path, score))
    return results


def run_evaluate(cache, args, query_names=None):
    rows = evaluation.evaluate_threshold(
        cache, args.threshold, query_names,
        out_root=config.RESULTS_DIR if args.save_results else None
    )
    # SCORING POINTS 3-4: report precision and recall for every query.
    print("Evaluation at threshold %.4f" % args.threshold)
    print("%-10s %10s %10s %10s" % ("query", "retrieved", "precision", "recall"))
    for row in rows:
        print("%-10s %10d %10.4f %10.4f" %
              (row["query"], row["retrieved"], row["precision"], row["recall"]))
    failed_p, failed_r = evaluation.means(rows, config.FAILED_QUERIES)
    all_p, all_r = evaluation.means(rows, config.QUERY_GROUPS)
    print("Mean precision on 4 failing queries: %.4f" % failed_p)
    print("Mean recall on 4 failing queries:    %.4f" % failed_r)
    print("Mean precision on all 7 queries:     %.4f" % all_p)
    print("Mean recall on all 7 queries:        %.4f" % all_r)
    report = args.report or os.path.join(config.RESULTS_DIR, "evaluation.md")
    top1_rows, _ = evaluation.evaluate_top1(cache, query_names, verbose=False)
    evaluation.write_markdown_report(top1_rows, rows, args.threshold, report)
    print("Report written to %s" % report)
    return rows


def run_demo(cache, args):
    """Default executable mode: top-1, full result lists, precision and recall."""
    top1_rows, hits = evaluation.evaluate_top1(cache, verbose=False)
    print("Top-1 accuracy: %d/%d" % (hits, len(top1_rows)))
    rows = evaluation.evaluate_threshold(
        cache, args.threshold, out_root=config.RESULTS_DIR
    )
    for row in rows:
        name = row["query"]
        result_dir = os.path.join(config.RESULTS_DIR, name)
        print("Retrieved images for %s (threshold %.4f):" %
              (name, args.threshold))
        for rank, path, score in _read_saved_results(result_dir):
            print("  %3d  %s  similarity=%.6f" % (rank, path, score))
        print("  precision=%.4f recall=%.4f" %
              (row["precision"], row["recall"]))
    failed_p, failed_r = evaluation.means(rows, config.FAILED_QUERIES)
    all_p, all_r = evaluation.means(rows, config.QUERY_GROUPS)
    print("Mean precision on 4 failing queries: %.4f" % failed_p)
    print("Mean recall on 4 failing queries:    %.4f" % failed_r)
    print("Mean precision on all 7 queries:     %.4f" % all_p)
    print("Mean recall on all 7 queries:        %.4f" % all_r)
    report = os.path.join(config.RESULTS_DIR, "evaluation.md")
    evaluation.write_markdown_report(top1_rows, rows, args.threshold, report)
    print("Report written to %s" % report)


def _read_saved_results(result_dir):
    """Read the CSV produced by threshold retrieval for display."""
    csv_path = os.path.join(result_dir, "retrieved.csv")
    rows = []
    if os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8") as handle:
            next(handle, None)
            for line in handle:
                parts = line.rstrip("\n").split(",")
                if len(parts) == 3:
                    rows.append((int(parts[0]), parts[1], float(parts[2])))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Basic image retrieval pipeline")
    parser.add_argument("--mode", default="demo",
                        choices=["demo", "build-cache", "top1", "retrieve", "evaluate"])
    parser.add_argument("--query", help="one of: %s" % ", ".join(config.QUERY_GROUPS))
    parser.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--out", help="output folder for threshold retrieval")
    parser.add_argument("--report", help="path of the Markdown report")
    parser.add_argument("--save-results", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if args.mode == "build-cache":
        database.build_cache()
        return
    if not os.path.exists(config.CACHE_PATH):
        database.build_cache()
    cache = database.load_cache()

    if args.mode == "top1":
        run_top1(cache, args)
    elif args.mode == "retrieve":
        run_retrieve(cache, args)
    elif args.mode == "evaluate":
        run_evaluate(cache, args)
    else:
        run_demo(cache, args)

    # Keep the console open only when a human double-clicks the executable.
    if getattr(sys, "frozen", False) and sys.stdin is not None and sys.stdin.isatty():
        try:
            input("Press Enter to exit ...")
        except EOFError:
            pass


if __name__ == "__main__":
    main()
