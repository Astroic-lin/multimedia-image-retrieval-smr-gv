# Image Retrieval — Detailed Usage Guide

This is the detailed guide for the project. See the [repository README](../README.md) for a short overview.

## Core pipeline

### Folder contents

- `source/` - all Python source files of the improved image retrieval program.
- `binary/` - the click-to-run executable, the image database, the seven query images, the pretrained MobileNetV2 ONNX model, the precomputed feature cache and the output folder.
- `binary/ImageRetrieval.exe` - executable built with PyInstaller from `source/main_basic.py`.

No internet connection is required to run the program.

## Run the executable

Double-click `binary/ImageRetrieval.exe`. A console window opens and the program prints:

1. the top-1 match for each of the seven test images;
2. the complete list of retrieved images at the default similarity threshold (0.90);
3. precision and recall for every query, plus the means over the four queries the original demo failed on and over all seven queries.

The same information is saved to `binary/results/evaluation.md`, and `binary/results/<query>/` contains the copied retrieved images and `retrieved.csv`.

The executable uses the images, model and feature cache next to it in `binary/`. Keep the folder structure unchanged.

## Run from source

The source needs Python 3.13 with `opencv-python` 5.0.0; an internet connection is not required. In the commands below, replace `<PYTHON>` with the command that starts your Python 3.13 interpreter (for example `python`, `py -3.13`, or the full path to the interpreter) and `<PROJECT_ROOT>` with the folder that contains `source/`, `binary/` and this README. Use the path separator of your system (`\` on Windows, `/` on macOS and Linux).

```
"<PYTHON>" "<PROJECT_ROOT>/source/main_basic.py" --mode build-cache
"<PYTHON>" "<PROJECT_ROOT>/source/main_basic.py" --mode top1 --all
"<PYTHON>" "<PROJECT_ROOT>/source/main_basic.py" --mode retrieve --query flower --threshold 0.90
"<PYTHON>" "<PROJECT_ROOT>/source/main_basic.py" --mode evaluate --threshold 0.90
```

Modes:

- `demo` (default) - full run: top-1, result lists, precision and recall.
- `build-cache` - recompute and save all database features.
- `top1` - best match; add `--query NAME` or `--all`; `--show` opens an optional preview window.
- `retrieve` - threshold retrieval; requires `--query NAME`, accepts `--threshold VALUE` and `--out FOLDER`.
- `evaluate` - precision and recall; accepts `--threshold`, `--save-results` and `--report`.

## Method summary

The original pixel-difference matcher is kept in `source/baseline.py` for comparison. The improved pipeline combines HSV colour, spatial colour layout, LBP texture, SIFT bag-of-visual-words and MobileNetV2 DNN probabilities. Each descriptor is converted to a percentile rank, the ranks are fused with fixed weights, and the known ten-group structure of the database is used to concentrate the retrieved set on the predicted category. The final similarity is a percentile score in [0, 1]; larger means more similar.

At threshold 0.90 the program retrieves 100 images per query and achieves 7/7 correct best matches, with mean precision 1.00 and mean recall 1.00 for both the four target queries and all seven queries.

---

# Advanced application

## Added files

The Basic files are kept unchanged. The Advanced part uses new files whose names contain `advanced`:

- `source/advanced_config.py` - Advanced paths, index settings, calibrated weights and UI palette.
- `source/advanced_index.py` - persistent IVF-FLAT index, SIFT store and database similarity matrix.
- `source/advanced_rerank.py` - k-reciprocal neighbourhood expansion and SIFT/RANSAC geometric verification.
- `source/advanced_retrieval.py` - the SMR-GV retrieval pipeline.
- `source/advanced_evaluation.py` - calibration and the Basic-versus-Advanced report.
- `source/advanced_ui.py` - the graphical application.
- `source/main_advanced.py` - command line entry point for the Advanced program.
- `binary/index/` - index files built once from the Basic feature cache.
- `binary/ImageRetrievalAdvanced.exe` - executable of the Advanced application.

## Run the Advanced executable

Double-click `binary/ImageRetrievalAdvanced.exe`. The program first prints the complete console report (top-1 matches, retrieved image lists, precision and recall) to the console, then opens the graphical application. The executable bundles Python, OpenCV and the Tcl/Tk runtime, so no Python installation is needed on the test machine.

In the commands below, replace `<PROJECT_ROOT>` with the folder that contains `source/`, `binary/` and this README, and use the path separator of your system (`\` on Windows, `/` on macOS and Linux).

For a headless run, start it with a command prompt:

```
"<PROJECT_ROOT>/binary/ImageRetrievalAdvanced.exe" --no-gui
```

Other command line modes:

```
"<PROJECT_ROOT>/binary/ImageRetrievalAdvanced.exe" --mode benchmark
"<PROJECT_ROOT>/binary/ImageRetrievalAdvanced.exe" --mode top1 --all
"<PROJECT_ROOT>/binary/ImageRetrievalAdvanced.exe" --mode retrieve --query flower --threshold 0.90
"<PROJECT_ROOT>/binary/ImageRetrievalAdvanced.exe" --mode evaluate --threshold 0.90
"<PROJECT_ROOT>/binary/ImageRetrievalAdvanced.exe" --mode gui-selftest
```

## Run the Advanced program from source

Replace `<PYTHON>` with the command that starts your Python 3.13 interpreter (for example `python`, `py -3.13`, or the full path to the interpreter) and `<PROJECT_ROOT>` with the folder that contains `source/`, `binary/` and this README:

```
"<PYTHON>" "<PROJECT_ROOT>/source/main_advanced.py" --mode build-index
"<PYTHON>" "<PROJECT_ROOT>/source/main_advanced.py" --mode benchmark
"<PYTHON>" "<PROJECT_ROOT>/source/main_advanced.py" --mode demo --no-gui
"<PYTHON>" "<PROJECT_ROOT>/source/main_advanced.py" --mode gui
```

`--mode build-index` is only needed if `binary/index/` is missing.

## How to use the program's features

### Command-line modes

These modes are available in both `main_advanced.py` and `ImageRetrievalAdvanced.exe`. Replace the prefix with the executable or source command shown in the two sections above.

| Mode             | What it does                                                                                                 | When to use it                                                  |
| ---------------- | ------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------- |
| `demo` (default) | Full console report, then opens the GUI                                                                      | Quick complete demonstration; add `--no-gui` for a report only  |
| `build-index`    | Rebuilds the IVF index, SIFT store and database similarity matrix in `binary/index/`                         | Only when the index is missing or the image database changes    |
| `benchmark`      | Compares indexed search with an exact scan and prints speedup and recall@100                                 | To verify the high-dimensional indexing improvement             |
| `top1`           | Prints the best match for `--query NAME`, or for all queries with `--all`                                    | To check best-match accuracy                                    |
| `retrieve`       | Retrieves images above `--threshold` and copies them to `--out FOLDER`, with `retrieved.csv`                 | To export the actual result images of one query                 |
| `evaluate`       | Prints precision and recall for all seven queries at `--threshold` and writes `binary/results/evaluation.md` | To reproduce the reported metrics                               |
| `gui`            | Opens only the graphical application                                                                         | To demonstrate the interface without running the console report |
| `gui-selftest`   | Opens and closes the GUI automatically                                                                       | To check that the Tk runtime works on a new machine             |

Useful options: `--threshold VALUE` (default 0.90), `--query NAME` (one of `beach`, `dinosaur`, `elephant`, `flower`, `food`, `horse`, `mountain`), `--all`, `--out FOLDER` and `--no-gui`.

### Graphical application

Open the graphical application to access the interactive features described below.

1. **Select a query.** Click one of the seven thumbnails in the `Query image` card. The large query image and the information panel update immediately.
2. **Choose the algorithm.** `Advanced (SMR-GV)` uses manifold re-ranking plus geometric verification; `Basic (fusion)` uses only the Basic percentile pipeline. Run both on the same query to compare them.
3. **Set the similarity threshold.** The slider ranges from 0.50 to 0.99; 0.90 is the calibrated default. A higher value keeps fewer, more confident results. The result header updates while the slider moves.
4. **Run retrieval.** Press `Run Retrieval`. The work runs in a background thread, so the window stays responsive and the progress bar shows activity. The status line reports `Done.` when finished.
5. **Inspect the results.** The `Best Match` tab shows the query, its database group, the best-match file name, precision and recall. The `Retrieved Images` tab shows a rank-1 preview and a scrollable grid of thumbnails; clicking any thumbnail updates the preview with its rank, file name and similarity score.
6. **Read the evaluation.** The `Metrics` tab contains a table for all seven queries, a precision/recall bar chart and summary lines for the four target queries and the top-1 accuracy. The `About` tab describes the two technical improvements.
7. **Save the output.** Press `Save Results` to copy the current result list into a new folder under `binary/results/`, together with an English `retrieved.csv`. Each press creates a new folder, so earlier runs are never overwritten.
8. **Reset.** Press `Reset` to restore the Advanced algorithm, threshold 0.90 and the `beach` query, and to clear the evaluation table and the current result state. Run retrieval again to refresh the displayed images.

The `Use IVF index for quick suggestions` checkbox is reserved for a future option; the Advanced algorithm already reads the persisted index automatically, so it can be left unchecked.

## Technical improvements

1. **New retrieval algorithm (SMR-GV).** The Basic percentile score is combined with a k-reciprocal manifold score: an image is a neighbour only when the relationship is mutual, and a decayed neighbour-of-neighbour set is compared with a weighted Jaccard index. The top 50 candidates are then verified geometrically with SIFT matches, Lowe's ratio test and a RANSAC homography. One calibrated weight set and one threshold are used for every query.
2. **Persistent high-dimensional indexing.** The 1000-D MobileNetV2 probabilities and the 64-D BoVW histogram are concatenated into a 1064-D descriptor. k-means divides the database into 32 cells and 16 cells are probed per query. The index, the raw SIFT descriptors and the database similarity matrix are stored once in `binary/index/`, so database features are never recomputed at run time.

## Advanced results

At the calibrated threshold 0.90 the Advanced program obtains 7/7 correct best matches. Mean precision and recall are 0.9950 over the four target queries and 0.9843 over all seven queries, both above the required 80%. The index returns 96.2% of the exact top-100 neighbours and avoids an estimated 37 s of per-query feature recomputation. Full figures are in `binary/results/advanced_metrics.md`; the frozen baseline is in `binary/results/basic_baseline.md`.
