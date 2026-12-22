# Image Retrieval Studio

A content-based image retrieval system written in Python and OpenCV. Given a query image, the system searches a 1,000-image database and returns the most similar images. The project includes a core matching pipeline, an advanced application with semantic re-ranking and a persistent high-dimensional index, and an interactive graphical interface.

## Highlights

- **Multi-descriptor fusion** — combines HSV colour, spatial colour layout, LBP texture, SIFT bag-of-visual-words and MobileNetV2 deep embeddings, using percentile-rank fusion with a learned category prior.
- **Advanced re-ranking (SMR-GV)** — adds a k-reciprocal manifold cue and a SIFT/RANSAC geometric-verification cue to improve ranking quality.
- **Fast indexed search** — a persisted 1064-D IVF-FLAT index enables approximate nearest-neighbour search with a large speedup over exact recomputation.
- **Interactive GUI** — a Tkinter application to run queries, compare algorithms, tune thresholds and inspect results.
- **Self-contained** — prebuilt Windows executables bundle Python, OpenCV and the Tcl/Tk runtime; no internet connection is required at run time.

## Repository layout

```
.
├── README.md                       # this file
├── demo.py                         # early exploratory demo (pixel difference / SIFT)
├── Report.docx                     # project report
└── program/
    ├── README.md                   # detailed usage guide
    ├── source/                     # Python modules
    │   ├── main_basic.py           # core pipeline CLI
    │   ├── main_advanced.py        # advanced application CLI / GUI entry
    │   ├── config.py, advanced_config.py
    │   ├── features.py, dnn_features.py, database.py
    │   ├── retrieval.py, evaluation.py
    │   ├── advanced_index.py, advanced_rerank.py
    │   ├── advanced_retrieval.py, advanced_evaluation.py
    │   ├── advanced_ui.py
    │   └── baseline.py             # original pixel-difference baseline
    └── binary/
        ├── ImageRetrieval.exe          # core pipeline executable
        ├── ImageRetrievalAdvanced.exe  # advanced application executable
        ├── image.orig/                 # 1,000-image database
        ├── image.query/                # seven query images
        ├── cache/features.npz          # precomputed database features
        ├── models/mobilenetv2.onnx     # pretrained MobileNetV2 model
        ├── index/                      # persisted IVF index and SIFT store
        └── results/                    # evaluation reports and result lists
```

## Quick start

On Windows, double-click `program/binary/ImageRetrieval.exe` to run the core pipeline, or `program/binary/ImageRetrievalAdvanced.exe` to run the advanced application (console report followed by the GUI).

The executables use the files next to them under `program/binary/`. Keep that folder structure unchanged.

## Run from source

Requirements: Python 3.13 and `opencv-python`. No internet connection is needed at run time.

Replace `<PYTHON>` with your Python command and `<PROJECT_ROOT>` with the folder that contains `program/`:

```bash
"<PYTHON>" "<PROJECT_ROOT>/program/source/main_basic.py" --mode demo
"<PYTHON>" "<PROJECT_ROOT>/program/source/main_advanced.py" --mode demo --no-gui
"<PYTHON>" "<PROJECT_ROOT>/program/source/main_advanced.py" --mode gui
```

Common modes for both entry points:

| Mode | Description |
| ---- | ----------- |
| `demo` | Full run: top-1 matches, retrieved lists, precision and recall |
| `top1` | Best match for one query (`--query NAME`) or all (`--all`) |
| `retrieve` | Retrieve images above `--threshold`, copy them to `--out FOLDER` |
| `evaluate` | Print and save precision/recall metrics |

Advanced-only modes: `build-index` (rebuild the persisted index), `benchmark` (indexed search vs. exact scan), `gui` (open only the interface), `gui-selftest` (verify the Tk runtime).

See [program/README.md](program/README.md) for the full mode list, GUI walkthrough and method details.

## Results

| Metric | Core pipeline | Advanced application |
| ------ | ------------- | -------------------- |
| Top-1 accuracy | 7 / 7 | 7 / 7 |
| Mean precision / recall (four target queries) | 1.0000 | 0.9950 |
| Mean precision / recall (all seven queries) | 1.0000 | 0.9843 |
| Index recall@100 | — | 0.9620 |
| Indexed query time | — | ~0.0018 s (about 19,000× faster than exact recomputation) |

Full figures are under `program/binary/results/`.

## Notes

- The query names are `beach`, `dinosaur`, `elephant`, `flower`, `food`, `horse` and `mountain`.
- `demo.py` is the original exploratory script kept for comparison; the main implementation is under `program/source/`.
- The graphical interface builds on Python's standard `tkinter` library.
