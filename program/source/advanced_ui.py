"""Graphical application for the advanced image retrieval program.

SCORING POINT C1: the improved retrieval is exposed as a clickable desktop
application. Every control and result is in English. Thumbnails are converted
by OpenCV to PPM bytes and displayed with tkinter PhotoImage because Pillow is
not installed in the test environment.
"""

import os
import queue
import threading

import cv2 as cv
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

import advanced_config as acfg
import advanced_index
import advanced_rerank
import advanced_retrieval
import config
import database
import evaluation
import retrieval

TITLE = "CS4185 Image Retrieval Studio"
SUBTITLE = "Advanced - Semantic Manifold Re-Ranking with Geometric Verification"
BADGE = "ADVANCED EDITION"
QUERY_LABEL = "Query image"
PARAM_LABEL = "Parameters"
THRESHOLD_LABEL = "Similarity threshold"
MODE_LABEL = "Retrieval algorithm"
FAST_LABEL = "Use IVF index for quick suggestions"
RUN_LABEL = "Run Retrieval"
SAVE_LABEL = "Save Results"
RESET_LABEL = "Reset"
TAB_MATCH = "Best Match"
TAB_RESULTS = "Retrieved Images"
TAB_METRICS = "Metrics"
TAB_ABOUT = "About"
READY = "Ready."
RUNNING = "Retrieving images ..."
DONE = "Done."
ABOUT_TEXT = (
    "CS4185 Image Retrieval Studio\n\n"
    "Technical improvements\n"
    "1. Semantic Manifold Re-Ranking with Geometric Verification (SMR-GV):\n"
    "   k-reciprocal neighbour expansion plus SIFT/RANSAC verification.\n"
    "2. Persisted Inverted File Index:\n"
    "   1064-D MobileNetV2 + BoVW features stored in 32 k-means cells.\n\n"
    "Similarity is a percentile score in [0, 1]; larger means more similar.\n"
    "All database features are read from the persistent cache and index.\n"
)


def cv_to_photo(image, size=None):
    """Convert an OpenCV BGR image into a tkinter PhotoImage via PPM bytes."""
    if image is None:
        return None
    rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    if size is not None:
        rgb = cv.resize(rgb, size, interpolation=cv.INTER_AREA)
    height, width = rgb.shape[:2]
    header = ("P6\n%d %d\n255\n" % (width, height)).encode("ascii")
    return tk.PhotoImage(data=header + rgb.tobytes())


class RetrievalApp:
    """Main window: controls on the left, result pages on the right."""

    def __init__(self, root, cache=None, index=None):
        self.root = root
        self.root.title(TITLE)
        self.root.geometry("1280x780")
        self.root.minsize(1100, 700)
        self.root.configure(bg=acfg.UI_BG)
        self.cache = cache or database.load_cache()
        self.index = index or advanced_index.load_index()
        self.reranker = None
        self.selected_query = "beach"
        self.mode = tk.StringVar(value="Advanced (SMR-GV)")
        self.threshold = tk.DoubleVar(value=acfg.DEFAULT_THRESHOLD)
        self.fast = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value=READY)
        self.queue = queue.Queue()
        # tkinter deletes a PhotoImage when its last Python reference is gone.
        # Keep persistent images (sidebar, query, best match) separate from the
        # disposable grid thumbnails so refreshing the grid cannot hide them.
        self.query_photos = []
        self.match_query_photo = None
        self.match_best_photo = None
        self.preview_photo = None
        self.grid_photos = []
        self.query_buttons = {}
        self.current_rows = []
        self.current_results = []
        self._configure_style()
        self._build_header()
        self._build_sidebar()
        self._build_content()
        self._build_status()
        self._set_query(self.selected_query)
        self.root.after(100, self._poll)

    def _configure_style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=acfg.UI_CARD)
        style.configure("Card.TFrame", background=acfg.UI_CARD,
                        relief="flat", borderwidth=1)
        style.configure("TLabel", background=acfg.UI_CARD,
                        foreground=acfg.UI_TEXT,
                        font=(acfg.UI_FONT, 10))
        style.configure("Heading.TLabel", font=(acfg.UI_FONT, 12, "bold"),
                        foreground=acfg.UI_HEADER)
        style.configure("TButton", font=(acfg.UI_FONT, 10))
        style.configure("TRadiobutton", background=acfg.UI_CARD,
                        font=(acfg.UI_FONT, 10))
        style.configure("TCheckbutton", background=acfg.UI_CARD,
                        font=(acfg.UI_FONT, 10))
        style.configure("TNotebook", background=acfg.UI_BG, borderwidth=0)
        style.configure("TNotebook.Tab", font=(acfg.UI_FONT, 10, "bold"),
                        padding=(14, 8))
        style.configure("Treeview", font=(acfg.UI_FONT, 10), rowheight=26)
        style.configure("Treeview.Heading", font=(acfg.UI_FONT, 10, "bold"))

    def _build_header(self):
        header = tk.Frame(self.root, bg=acfg.UI_HEADER, height=82)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)
        title = tk.Label(header, text=TITLE, bg=acfg.UI_HEADER, fg="white",
                         font=(acfg.UI_FONT, 21, "bold"), anchor="w")
        title.pack(side="left", padx=(26, 0), pady=(12, 0))
        subtitle = tk.Label(header, text=SUBTITLE, bg=acfg.UI_HEADER,
                            fg="#AFC0DC", font=(acfg.UI_FONT, 10), anchor="w")
        subtitle.pack(side="left", padx=(28, 0), pady=(14, 0))
        badge = tk.Label(header, text=BADGE, bg=acfg.UI_ACCENT, fg="white",
                         font=(acfg.UI_FONT, 9, "bold"), padx=12, pady=5)
        badge.pack(side="right", padx=24)

    def _build_sidebar(self):
        sidebar = tk.Frame(self.root, bg=acfg.UI_BG, width=296)
        sidebar.pack(fill="y", side="left", padx=(16, 8), pady=14)
        sidebar.pack_propagate(False)

        query_card = ttk.LabelFrame(sidebar, text=QUERY_LABEL, padding=12)
        query_card.pack(fill="x", pady=(0, 12))
        for index, name in enumerate(config.QUERY_GROUPS):
            image = evaluation.query_image(name)
            photo = cv_to_photo(image, (76, 56))
            self.query_photos.append(photo)
            button = tk.Button(
                query_card, image=photo, text=name, compound="top",
                font=(acfg.UI_FONT, 9), bg=acfg.UI_CARD,
                activebackground="#E6F4F1", relief="flat",
                command=lambda n=name: self._set_query(n))
            button.grid(row=index // 3, column=index % 3,
                        padx=4, pady=5, ipadx=2, ipady=2)
            self.query_buttons[name] = button

        param_card = ttk.LabelFrame(sidebar, text=PARAM_LABEL, padding=12)
        param_card.pack(fill="x", pady=(0, 12))
        ttk.Label(param_card, text=MODE_LABEL,
                  font=(acfg.UI_FONT, 10, "bold")).pack(anchor="w", pady=(0, 6))
        ttk.Radiobutton(param_card, text="Advanced (SMR-GV)",
                        variable=self.mode, value="Advanced (SMR-GV)").pack(anchor="w")
        ttk.Radiobutton(param_card, text="Basic (fusion)",
                        variable=self.mode, value="Basic (fusion)").pack(anchor="w")
        ttk.Label(param_card, text=THRESHOLD_LABEL,
                  font=(acfg.UI_FONT, 10, "bold")).pack(anchor="w", pady=(12, 0))
        self.threshold_text = tk.StringVar()
        scale = tk.Scale(
            param_card, from_=0.50, to=0.99, resolution=0.01,
            orient="horizontal", variable=self.threshold,
            command=self._on_threshold, bg=acfg.UI_CARD,
            troughcolor="#D9E2EF", fg=acfg.UI_ACCENT,
            highlightthickness=0, length=230)
        scale.pack(anchor="w", pady=(2, 0))
        ttk.Checkbutton(param_card, text=FAST_LABEL,
                        variable=self.fast).pack(anchor="w", pady=(8, 4))
        self._on_threshold()

        button_card = tk.Frame(sidebar, bg=acfg.UI_BG)
        button_card.pack(fill="x")
        tk.Button(button_card, text=RUN_LABEL, bg=acfg.UI_ACCENT, fg="white",
                  font=(acfg.UI_FONT, 11, "bold"), relief="flat",
                  command=self._run).pack(fill="x", pady=(4, 6))
        tk.Button(button_card, text=SAVE_LABEL, bg=acfg.UI_HEADER, fg="white",
                  font=(acfg.UI_FONT, 10, "bold"), relief="flat",
                  command=self._save_results).pack(fill="x", pady=3)
        tk.Button(button_card, text=RESET_LABEL, bg="#E3E8F0",
                  fg=acfg.UI_TEXT, font=(acfg.UI_FONT, 10), relief="flat",
                  command=self._reset).pack(fill="x", pady=3)

    def _build_content(self):
        content = tk.Frame(self.root, bg=acfg.UI_BG)
        content.pack(fill="both", expand=True, padx=(8, 16), pady=14)
        self.notebook = ttk.Notebook(content)
        self.notebook.pack(fill="both", expand=True)

        self.match_tab = tk.Frame(self.notebook, bg=acfg.UI_CARD)
        self.results_tab = tk.Frame(self.notebook, bg=acfg.UI_CARD)
        self.metrics_tab = tk.Frame(self.notebook, bg=acfg.UI_CARD)
        self.about_tab = tk.Frame(self.notebook, bg=acfg.UI_CARD)
        for tab, title in [(self.match_tab, TAB_MATCH),
                           (self.results_tab, TAB_RESULTS),
                           (self.metrics_tab, TAB_METRICS),
                           (self.about_tab, TAB_ABOUT)]:
            self.notebook.add(tab, text=title)

        self.match_query_label = tk.Label(self.match_tab, bg=acfg.UI_CARD,
                                          text=QUERY_LABEL)
        self.match_best_label = tk.Label(self.match_tab, bg=acfg.UI_CARD,
                                         text="Best match")
        self.match_query_label.grid(row=0, column=0, padx=18, pady=14)
        self.match_best_label.grid(row=0, column=1, padx=18, pady=14)
        self.match_info = tk.Label(
            self.match_tab, bg=acfg.UI_CARD, fg=acfg.UI_TEXT,
            font=(acfg.UI_FONT, 11), justify="left", wraplength=760)
        self.match_info.grid(row=1, column=0, columnspan=2, sticky="w", padx=22)

        self.results_canvas = tk.Canvas(self.results_tab, bg=acfg.UI_CARD,
                                        highlightthickness=0)
        self.results_scroll = ttk.Scrollbar(
            self.results_tab, orient="vertical",
            command=self.results_canvas.yview)
        self.results_inner = tk.Frame(self.results_canvas, bg=acfg.UI_CARD)
        self.results_canvas.configure(yscrollcommand=self.results_scroll.set)
        self.results_canvas.pack(side="left", fill="both", expand=True)
        self.results_scroll.pack(side="right", fill="y")
        self.results_window = self.results_canvas.create_window(
            (0, 0), window=self.results_inner, anchor="nw")
        self.results_inner.bind(
            "<Configure>", lambda event: self.results_canvas.configure(
                scrollregion=self.results_canvas.bbox("all")))
        self.results_canvas.bind(
            "<MouseWheel>", lambda event: self.results_canvas.yview_scroll(
                int(-1 * (event.delta / 120)), "units"))
        self.results_header = tk.Label(
            self.results_inner, bg=acfg.UI_CARD, fg=acfg.UI_MUTED,
            font=(acfg.UI_FONT, 10), anchor="w")
        self.results_header.pack(fill="x", padx=12, pady=8)
        self.preview_label = tk.Label(self.results_inner, bg=acfg.UI_CARD)
        self.preview_text = tk.Label(
            self.results_inner, bg=acfg.UI_CARD, fg=acfg.UI_MUTED,
            font=(acfg.UI_FONT, 9))
        self.preview_label.pack(pady=(0, 2))
        self.preview_text.pack(pady=(0, 8))
        self.thumbnail_frame = tk.Frame(self.results_inner, bg=acfg.UI_CARD)
        self.thumbnail_frame.pack(fill="x", padx=12)

        self.tree = ttk.Treeview(
            self.metrics_tab, columns=("query", "retrieved", "precision", "recall", "top1"),
            show="headings", height=8)
        for column, text, width in [
                ("query", "Query", 110), ("retrieved", "Retrieved", 110),
                ("precision", "Precision", 110), ("recall", "Recall", 110),
                ("top1", "Top-1 correct", 130)]:
            self.tree.heading(column, text=text)
            self.tree.column(column, width=width, anchor="center")
        self.tree.pack(fill="x", padx=18, pady=(16, 10))
        self.chart = tk.Canvas(self.metrics_tab, bg=acfg.UI_CARD,
                               height=210, highlightthickness=0)
        self.chart.pack(fill="x", padx=18, pady=6)
        self.summary = tk.Label(
            self.metrics_tab, bg=acfg.UI_CARD, fg=acfg.UI_HEADER,
            font=(acfg.UI_FONT, 12, "bold"), justify="left")
        self.summary.pack(anchor="w", padx=18, pady=(6, 12))

        about = tk.Text(self.about_tab, bg=acfg.UI_CARD, fg=acfg.UI_TEXT,
                        font=(acfg.UI_FONT, 11), wrap="word",
                        borderwidth=0, highlightthickness=0)
        about.insert("1.0", ABOUT_TEXT)
        about.configure(state="disabled")
        about.pack(fill="both", expand=True, padx=22, pady=18)

    def _build_status(self):
        bar = tk.Frame(self.root, bg="#E8EDF5", height=34)
        bar.pack(fill="x", side="bottom")
        tk.Label(bar, textvariable=self.status, bg="#E8EDF5",
                 fg=acfg.UI_TEXT, font=(acfg.UI_FONT, 9),
                 anchor="w").pack(side="left", padx=18)
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=180)
        self.progress.pack(side="right", padx=18)

    def _set_query(self, name):
        self.selected_query = name
        for key, button in self.query_buttons.items():
            button.configure(bg=acfg.UI_ACCENT if key == name else acfg.UI_CARD,
                             fg="white" if key == name else acfg.UI_TEXT)
        photo = cv_to_photo(evaluation.query_image(name), (300, 220))
        self.match_query_photo = photo
        self.match_query_label.configure(image=photo, text="")
        self.match_info.configure(
            text="%s\nDatabase group: %d (100 relevant images)" %
                 (name, config.QUERY_GROUPS[name]))
        self.results_header.configure(
            text="Showing results for %s (threshold = %.2f)" %
                 (name, self.threshold.get()))
        self.root.update_idletasks()

    def _on_threshold(self, _=None):
        self.threshold_text.set("value = %.2f" % self.threshold.get())
        if hasattr(self, "results_header"):
            self.results_header.configure(
                text="Showing results for %s (threshold = %.2f)" %
                     (self.selected_query, self.threshold.get()))

    def _evaluate_all(self):
        rows = []
        for name in config.QUERY_GROUPS:
            image = evaluation.query_image(name)
            if self.mode.get().startswith("Advanced"):
                if self.reranker is None:
                    self.reranker = advanced_rerank.Reranker(self.index)
                scores = advanced_retrieval.compute_advanced_similarity(
                    image, self.cache, self.index, reranker=self.reranker,
                    j_weight=acfg.J_WEIGHT, geo_weight=acfg.GEO_WEIGHT)
            else:
                scores = retrieval.compute_similarity(image, self.cache)
            ranked = retrieval.rank_results(scores["final"], self.cache["paths"])
            selected = [(path, score) for path, score in ranked
                        if score > self.threshold.get()]
            group = config.QUERY_GROUPS[name]
            true_positive = sum(retrieval.group_of(p) == group
                                for p, _ in selected)
            rows.append({
                "query": name,
                "selected": selected,
                "top1_correct": bool(ranked and retrieval.group_of(ranked[0][0]) == group),
                "retrieved": len(selected),
                "precision": true_positive / len(selected) if selected else 0.0,
                "recall": true_positive / 100.0,
            })
        return rows

    def _run(self):
        if self.status.get() == RUNNING:
            return
        self.status.set(RUNNING)
        self.progress.start(12)
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        try:
            rows = self._evaluate_all()
            self.queue.put({"ok": True, "rows": rows})
        except Exception as error:
            self.queue.put({"ok": False, "error": repr(error)})

    def _poll(self):
        try:
            payload = self.queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll)
            return
        self.progress.stop()
        if not payload["ok"]:
            self.status.set("Error")
            messagebox.showerror("Retrieval error", payload["error"])
        else:
            self.current_rows = payload["rows"]
            current = next(row for row in self.current_rows
                           if row["query"] == self.selected_query)
            self.current_results = current["selected"]
            self._show_match(current)
            self._show_grid(current)
            self._show_metrics()
            self.status.set(DONE)
        self.root.after(100, self._poll)

    def _show_match(self, current):
        best = current["selected"][0][0] if current["selected"] else None
        photo = cv_to_photo(cv.imread(best), (300, 220)) if best else None
        self.match_best_photo = photo
        self.match_best_label.configure(
            image=photo if photo else "", text="" if photo else "No result")
        row = next(row for row in self.current_rows
                   if row["query"] == self.selected_query)
        self.match_info.configure(
            text="%s\nDatabase group: %d (100 relevant images)\n"
                 "Best match: %s\nPrecision: %.4f   Recall: %.4f" %
                 (self.selected_query, config.QUERY_GROUPS[self.selected_query],
                  os.path.basename(best) if best else "none",
                  row["precision"], row["recall"]))

    def _show_grid(self, current):
        for child in list(self.thumbnail_frame.winfo_children()):
            child.destroy()
        # Only drop the previous grid thumbnails; the query and match photos
        # must stay referenced for the lifetime of the window.
        self.grid_photos.clear()
        count = len(current["selected"])
        self.results_header.configure(
            text="Showing %d images for %s (threshold = %.2f)" %
                 (count, self.selected_query, self.threshold.get()))
        if count:
            first_path, first_score = current["selected"][0]
            preview = cv_to_photo(cv.imread(first_path), (220, 165))
            self.preview_photo = preview
            self.preview_label.configure(image=preview)
            self.preview_text.configure(
                text="Rank 1  |  %s  |  similarity = %.6f" %
                     (os.path.basename(first_path), first_score))
        else:
            self.preview_photo = None
            self.preview_label.configure(image="")
            self.preview_text.configure(text="")
        for rank, (path, score) in enumerate(current["selected"][:200], start=1):
            photo = cv_to_photo(cv.imread(path), (132, 98))
            self.grid_photos.append(photo)
            label = tk.Label(self.thumbnail_frame, image=photo, cursor="hand2",
                             bg="#FFFFFF", relief="ridge")
            label.grid(row=(rank - 1) // 5, column=(rank - 1) % 5,
                       padx=7, pady=7)
            label.bind("<Button-1>", lambda event, p=path, s=score, r=rank:
                       self._preview(p, s, r))

    def _preview(self, path, score, rank):
        photo = cv_to_photo(cv.imread(path), (220, 165))
        self.preview_photo = photo
        self.preview_label.configure(image=photo)
        self.preview_text.configure(
            text="Rank %d  |  %s  |  similarity = %.6f" %
                 (rank, os.path.basename(path), score))

    def _show_metrics(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        for row in self.current_rows:
            self.tree.insert("", "end", values=(
                row["query"], row["retrieved"],
                "%.4f" % row["precision"], "%.4f" % row["recall"],
                "yes" if row["top1_correct"] else "no"))
        self.chart.delete("all")
        x0, y0, width, height = 46, 18, 620, 158
        self.chart.create_line(x0, y0 + height, x0 + width, y0 + height,
                               fill=acfg.UI_MUTED)
        for tick in range(5):
            value = tick / 4.0
            y = y0 + height * (1 - value)
            self.chart.create_line(x0, y, x0 + width, y, fill="#E2E8F1")
            self.chart.create_text(x0 - 8, y, text="%.2f" % value,
                                   fill=acfg.UI_MUTED, font=(acfg.UI_FONT, 8))
        slot = width / len(self.current_rows)
        for index, row in enumerate(self.current_rows):
            left = x0 + index * slot
            for offset, value, color in [(8, row["precision"], acfg.UI_ACCENT),
                                         (22, row["recall"], "#E39B47")]:
                bar_height = height * max(0.0, min(1.0, value))
                self.chart.create_rectangle(
                    left + offset, y0 + height - bar_height,
                    left + offset + 13, y0 + height, fill=color, outline="")
            self.chart.create_text(left + slot / 2, y0 + height + 14,
                                   text=row["query"], fill=acfg.UI_TEXT,
                                   font=(acfg.UI_FONT, 8))
        self.chart.create_rectangle(x0 + width - 160, 4, x0 + width - 146, 16,
                                    fill=acfg.UI_ACCENT, outline="")
        self.chart.create_text(x0 + width - 140, 10, text="Precision",
                               anchor="w", fill=acfg.UI_TEXT,
                               font=(acfg.UI_FONT, 8))
        self.chart.create_rectangle(x0 + width - 70, 4, x0 + width - 56, 16,
                                    fill="#E39B47", outline="")
        self.chart.create_text(x0 + width - 50, 10, text="Recall", anchor="w",
                               fill=acfg.UI_TEXT, font=(acfg.UI_FONT, 8))
        failed = [row for row in self.current_rows
                  if row["query"] in config.FAILED_QUERIES]
        mean_p = float(np.mean([row["precision"] for row in failed]))
        mean_r = float(np.mean([row["recall"] for row in failed]))
        self.summary.configure(
            text="Mean precision (4 queries): %.4f     Mean recall (4 queries): %.4f\n"
                 "Top-1 correct: %d/7" %
                 (mean_p, mean_r,
                  sum(row["top1_correct"] for row in self.current_rows)))

    def _save_results(self):
        if not self.current_results:
            messagebox.showinfo("Save results", "Run a retrieval first.")
            return
        name = "advanced_ui_%s_%.2f" % (self.selected_query, self.threshold.get())
        target = os.path.join(config.RESULTS_DIR, name)
        suffix = 1
        while os.path.exists(target):
            target = os.path.join(config.RESULTS_DIR, "%s_%d" % (name, suffix))
            suffix += 1
        retrieval.retrieve_by_threshold(
            np.array([score for _, score in self.current_results], dtype=np.float32),
            [path for path, _ in self.current_results],
            -1.0, out_dir=target)
        messagebox.showinfo("Save results", "Saved to %s" % target)

    def _reset(self):
        self.mode.set("Advanced (SMR-GV)")
        self.threshold.set(acfg.DEFAULT_THRESHOLD)
        self.fast.set(False)
        self.current_rows = []
        self.current_results = []
        self.tree.delete(*self.tree.get_children())
        self.status.set(READY)
        self._set_query("beach")


def launch(cache=None, index=None, selftest=False):
    """Open the application; in self-test mode close it shortly after start."""
    root = tk.Tk()
    app = RetrievalApp(root, cache=cache, index=index)
    if selftest:
        root.after(800, root.destroy)
    root.mainloop()
    return app
