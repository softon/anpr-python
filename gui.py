"""Desktop GUI for the Indian ANPR Benchmark application.

Uses the detection, OCR, video processing, and image-formatting functions
defined in ``main.py`` without modifying ``main.py``.
"""

import contextlib
import multiprocessing
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from PIL import Image, ImageTk

import main as anpr

RESAMPLE_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")


class _QueueLogStream:
    """Line-buffered stream that forwards printed output to the GUI log queue."""

    def __init__(self, event_queue, fallback_stream=None):
        self._queue = event_queue
        self._fallback = fallback_stream
        self._buf = ""

    def write(self, data):
        if self._fallback is not None:
            try:
                self._fallback.write(data)
            except Exception:
                pass
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                self._queue.put(("log", line))
        return len(data)

    def flush(self):
        if self._buf.strip():
            self._queue.put(("log", self._buf.strip()))
            self._buf = ""
        if self._fallback is not None:
            try:
                self._fallback.flush()
            except Exception:
                pass


def open_path_in_os(target_path):
    """Open a file or directory with the OS default handler."""
    path_str = str(Path(target_path).resolve())
    if sys.platform.startswith("win"):
        os.startfile(path_str)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path_str])
    else:
        subprocess.Popen(["xdg-open", path_str])


def bgr_to_photoimage(bgr_img, max_w, max_h):
    """Convert an OpenCV BGR image into a resized Tkinter PhotoImage."""
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_img)
    pil_img.thumbnail((max_w, max_h), RESAMPLE_LANCZOS)
    return ImageTk.PhotoImage(pil_img)


def save_excel_report(all_unique_plates, output_path):
    """Build and save the Excel report using main.make_high_res_excel_image."""
    xlsx_path = Path(output_path)
    if xlsx_path.exists() and xlsx_path.is_dir():
        xlsx_path = xlsx_path / anpr.DEFAULT_OUTPUT_FILE.name
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    tmp_files = []

    ws = wb.active
    ws.title = "Vehicle Number Plates"

    headers = [
        "Vehicle Image", "Plate Image", "Video", "Vehicle Type", "Plate Number",
        "Confidence", "Detection Count", "Best Frame", "Frame Range", "Plate Width (px)",
    ]
    ws.append(headers)

    header_fill = PatternFill(start_color="0D47A1", end_color="0D47A1", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    for col_idx in range(1, len(headers) + 1):
        c = ws.cell(row=1, column=col_idx)
        c.fill = header_fill
        c.font = header_font
        c.alignment = Alignment(horizontal="center", vertical="center")

    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 34
    ws.column_dimensions["C"].width = 16
    ws.column_dimensions["D"].width = 18
    ws.column_dimensions["E"].width = 22
    ws.column_dimensions["F"].width = 14
    ws.column_dimensions["G"].width = 16
    ws.column_dimensions["H"].width = 14
    ws.column_dimensions["I"].width = 20
    ws.column_dimensions["J"].width = 16

    sorted_plates = sorted(all_unique_plates.values(), key=lambda x: x["first_frame"])

    for row_idx, item in enumerate(sorted_plates, start=2):
        r = item["best_record"]

        xl_v_img = anpr.make_high_res_excel_image(r["vehicle_crop"], tmp_files, prefix=f"veh_{row_idx}")
        ws.add_image(xl_v_img, f"A{row_idx}")

        xl_p_img = anpr.make_high_res_excel_image(r["crop"], tmp_files, prefix=f"plate_{row_idx}")
        ws.add_image(xl_p_img, f"B{row_idx}")
        ws.row_dimensions[row_idx].height = anpr.EXCEL_IMG_HEIGHT * 0.75

        ws.cell(row=row_idx, column=3, value=r["video"]).alignment = Alignment(vertical="center")

        type_cell = ws.cell(row=row_idx, column=4, value=r.get("vehicle_type", "Vehicle"))
        type_cell.alignment = Alignment(horizontal="center", vertical="center")
        if r.get("vehicle_type") == "Motorcycle":
            type_cell.font = Font(bold=True, color="E65100")
        else:
            type_cell.font = Font(bold=True, color="1565C0")

        text_cell = ws.cell(row=row_idx, column=5, value=r["ocr_text"])
        text_cell.font = Font(bold=True, size=12)
        text_cell.alignment = Alignment(vertical="center")

        conf_cell = ws.cell(row=row_idx, column=6, value=r["confidence"])
        conf_cell.alignment = Alignment(vertical="center")
        if r["confidence"] >= 0.85:
            conf_cell.font = Font(color="1B5E20", bold=True)
        else:
            conf_cell.font = Font(color="0D47A1")

        ws.cell(row=row_idx, column=7, value=item["count"]).alignment = Alignment(vertical="center")
        ws.cell(row=row_idx, column=8, value=r["frame"]).alignment = Alignment(vertical="center")

        frame_range = (
            f"Frames {item['first_frame']} - {item['last_frame']}"
            if item["first_frame"] != item["last_frame"]
            else f"Frame {item['first_frame']}"
        )
        ws.cell(row=row_idx, column=9, value=frame_range).alignment = Alignment(vertical="center")
        ws.cell(row=row_idx, column=10, value=r["plate_width_px"]).alignment = Alignment(vertical="center")

    try:
        wb.save(str(xlsx_path))
    finally:
        for tmp_file in tmp_files:
            try:
                os.remove(tmp_file)
            except OSError:
                pass

    return sorted_plates, xlsx_path


class ANPRDesktopApp(tk.Tk):
    """Tkinter desktop interface for running ANPR on videos and inspecting results."""

    def __init__(self):
        super().__init__()
        self.title("Indian ANPR - Vehicle Number Plate Reader")
        self.geometry("1120x780")
        self.minsize(920, 640)

        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Header.TLabel", font=("Segoe UI", 14, "bold"))
        style.configure("SubHeader.TLabel", font=("Segoe UI", 9), foreground="#455A64")
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"))

        self.video_paths = []
        self.results = []
        self.last_saved_excel = None
        self.loaded_device = None
        self.worker_thread = None
        self.cancel_event = threading.Event()
        self.event_queue = queue.Queue()

        # Keep strong references to PhotoImages so Tkinter does not garbage-collect them
        self._veh_photo = None
        self._plate_photo = None

        self.output_var = tk.StringVar(value=str(anpr.DEFAULT_OUTPUT_FILE))
        self.frame_step_var = tk.StringVar(value="6")
        self.device_var = tk.StringVar(value="gpu:0")
        self.status_var = tk.StringVar(value="Ready. Add one or more videos and click Start ANPR.")
        self.preview_info_var = tk.StringVar(value="Select a detected plate from the table to inspect images.")

        self._build_ui()
        self._preload_default_videos()
        self.after(100, self._poll_events)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        root_frame = ttk.Frame(self, padding=12)
        root_frame.pack(fill=tk.BOTH, expand=True)

        # Header
        header = ttk.Frame(root_frame)
        header.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(header, text="Indian ANPR Benchmark", style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(
            header,
            text="Detect cars, trucks, and two-wheelers, extract Indian number plates, and export an Excel report.",
            style="SubHeader.TLabel",
        ).pack(anchor=tk.W)

        # Top configuration panel
        top_panel = ttk.Frame(root_frame)
        top_panel.pack(fill=tk.X, pady=(0, 8))
        top_panel.columnconfigure(0, weight=3)
        top_panel.columnconfigure(1, weight=2)

        # Left: Video list
        videos_box = ttk.LabelFrame(top_panel, text="Input Videos", padding=8)
        videos_box.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        videos_box.columnconfigure(0, weight=1)
        videos_box.rowconfigure(0, weight=1)

        list_frame = ttk.Frame(videos_box)
        list_frame.grid(row=0, column=0, sticky="nsew")
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)

        self.video_listbox = tk.Listbox(list_frame, height=5, selectmode=tk.EXTENDED)
        self.video_listbox.grid(row=0, column=0, sticky="nsew")
        v_scroll = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.video_listbox.yview)
        v_scroll.grid(row=0, column=1, sticky="ns")
        self.video_listbox.config(yscrollcommand=v_scroll.set)

        btn_col = ttk.Frame(videos_box)
        btn_col.grid(row=0, column=1, sticky="ns", padx=(8, 0))
        self.add_files_btn = ttk.Button(btn_col, text="Add Video(s)...", command=self._add_videos)
        self.add_files_btn.pack(fill=tk.X, pady=(0, 4))
        self.add_dir_btn = ttk.Button(btn_col, text="Add Folder...", command=self._add_folder)
        self.add_dir_btn.pack(fill=tk.X, pady=(0, 4))
        self.remove_btn = ttk.Button(btn_col, text="Remove", command=self._remove_selected)
        self.remove_btn.pack(fill=tk.X, pady=(0, 4))
        self.clear_btn = ttk.Button(btn_col, text="Clear", command=self._clear_videos)
        self.clear_btn.pack(fill=tk.X)

        # Right: Output & settings
        settings_box = ttk.LabelFrame(top_panel, text="Settings & Controls", padding=8)
        settings_box.grid(row=0, column=1, sticky="nsew")
        settings_box.columnconfigure(1, weight=1)

        ttk.Label(settings_box, text="Output Excel:").grid(row=0, column=0, sticky="w", pady=2)
        out_row = ttk.Frame(settings_box)
        out_row.grid(row=0, column=1, sticky="ew", pady=2, padx=(6, 0))
        out_row.columnconfigure(0, weight=1)
        self.output_entry = ttk.Entry(out_row, textvariable=self.output_var)
        self.output_entry.grid(row=0, column=0, sticky="ew")
        self.browse_out_btn = ttk.Button(out_row, text="Browse...", command=self._choose_output)
        self.browse_out_btn.grid(row=0, column=1, padx=(4, 0))

        opts_row = ttk.Frame(settings_box)
        opts_row.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 8))
        ttk.Label(opts_row, text="Frame Step:").pack(side=tk.LEFT)
        self.step_spin = ttk.Spinbox(opts_row, from_=1, to=60, width=6, textvariable=self.frame_step_var)
        self.step_spin.pack(side=tk.LEFT, padx=(6, 16))
        ttk.Label(opts_row, text="Device:").pack(side=tk.LEFT)
        self.device_combo = ttk.Combobox(
            opts_row,
            textvariable=self.device_var,
            values=("gpu:0", "cpu"),
            state="readonly",
            width=10,
        )
        self.device_combo.pack(side=tk.LEFT, padx=(6, 0))

        controls_row = ttk.Frame(settings_box)
        controls_row.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self.start_btn = ttk.Button(
            controls_row, text="Start ANPR", style="Primary.TButton", command=self._start_processing
        )
        self.start_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.stop_btn = ttk.Button(controls_row, text="Stop", command=self._stop_processing, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.open_excel_btn = ttk.Button(
            controls_row, text="Open Excel", command=self._open_excel, state=tk.DISABLED
        )
        self.open_excel_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.open_folder_btn = ttk.Button(
            controls_row, text="Open Folder", command=self._open_output_folder
        )
        self.open_folder_btn.pack(side=tk.LEFT)

        # Progress bar & status
        prog_frame = ttk.Frame(root_frame)
        prog_frame.pack(fill=tk.X, pady=(0, 8))
        self.progressbar = ttk.Progressbar(prog_frame, mode="determinate", maximum=100)
        self.progressbar.pack(fill=tk.X)
        ttk.Label(prog_frame, textvariable=self.status_var).pack(anchor=tk.W, pady=(3, 0))

        # Middle split: Results table + Image preview
        paned = ttk.PanedWindow(root_frame, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        table_box = ttk.LabelFrame(paned, text="Detected Unique Number Plates", padding=6)
        paned.add(table_box, weight=3)
        table_box.columnconfigure(0, weight=1)
        table_box.rowconfigure(0, weight=1)

        columns = ("plate", "type", "conf", "count", "frame", "range", "video")
        self.tree = ttk.Treeview(table_box, columns=columns, show="headings", selectmode="browse")
        headings = {
            "plate": ("Plate Number", 125),
            "type": ("Vehicle Type", 95),
            "conf": ("Confidence", 85),
            "count": ("Reads", 60),
            "frame": ("Best Frame", 85),
            "range": ("Frame Range", 130),
            "video": ("Video", 110),
        }
        for col, (title, width) in headings.items():
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, anchor=tk.CENTER if col != "video" else tk.W)

        self.tree.grid(row=0, column=0, sticky="nsew")
        tree_scroll = ttk.Scrollbar(table_box, orient=tk.VERTICAL, command=self.tree.yview)
        tree_scroll.grid(row=0, column=1, sticky="ns")
        self.tree.config(yscrollcommand=tree_scroll.set)
        self.tree.bind("<<TreeviewSelect>>", self._on_select_result)

        preview_box = ttk.LabelFrame(paned, text="Vehicle & Plate Preview", padding=8)
        paned.add(preview_box, weight=2)
        ttk.Label(preview_box, textvariable=self.preview_info_var, wraplength=340).pack(anchor=tk.W, pady=(0, 8))

        ttk.Label(preview_box, text="Vehicle Detection:").pack(anchor=tk.W)
        self.vehicle_img_label = ttk.Label(preview_box, text="No selection", anchor=tk.CENTER, relief=tk.GROOVE)
        self.vehicle_img_label.pack(fill=tk.BOTH, expand=True, pady=(2, 8))

        ttk.Label(preview_box, text="Cropped Plate:").pack(anchor=tk.W)
        self.plate_img_label = ttk.Label(preview_box, text="No selection", anchor=tk.CENTER, relief=tk.GROOVE)
        self.plate_img_label.pack(fill=tk.X, pady=(2, 0), ipady=10)

        # Bottom activity log
        log_box = ttk.LabelFrame(root_frame, text="Activity Log", padding=6)
        log_box.pack(fill=tk.X)
        log_box.columnconfigure(0, weight=1)
        self.log_text = tk.Text(log_box, height=6, wrap=tk.WORD, state=tk.DISABLED)
        self.log_text.grid(row=0, column=0, sticky="ew")
        log_scroll = ttk.Scrollbar(log_box, orient=tk.VERTICAL, command=self.log_text.yview)
        log_scroll.grid(row=0, column=1, sticky="ns")
        self.log_text.config(yscrollcommand=log_scroll.set)

    def _preload_default_videos(self):
        for vp in anpr.resolve_video_files([]):
            self._append_video(vp)

    def _append_video(self, path):
        resolved = Path(path).resolve()
        if resolved not in self.video_paths:
            self.video_paths.append(resolved)
            self.video_listbox.insert(tk.END, str(path))

    def _add_videos(self):
        ext_pattern = " ".join(f"*{ext}" for ext in sorted(anpr.VIDEO_EXTENSIONS))
        files = filedialog.askopenfilenames(
            title="Select Traffic Video(s)",
            filetypes=[("Video files", ext_pattern), ("All files", "*.*")],
        )
        for f in files:
            self._append_video(Path(f))

    def _add_folder(self):
        folder = filedialog.askdirectory(title="Select Folder Containing Videos")
        if not folder:
            return
        found = anpr.resolve_video_files([folder])
        if not found:
            messagebox.showinfo("No Videos Found", f"No supported video files were found in:\n{folder}")
            return
        for vp in found:
            self._append_video(vp)

    def _remove_selected(self):
        indices = list(self.video_listbox.curselection())
        for idx in reversed(indices):
            self.video_listbox.delete(idx)
            del self.video_paths[idx]

    def _clear_videos(self):
        self.video_listbox.delete(0, tk.END)
        self.video_paths.clear()

    def _choose_output(self):
        current = Path(self.output_var.get() or anpr.DEFAULT_OUTPUT_FILE)
        selected = filedialog.asksaveasfilename(
            title="Save Excel Report As",
            initialdir=str(current.parent),
            initialfile=current.name,
            defaultextension=".xlsx",
            filetypes=[("Excel Workbook", "*.xlsx"), ("All files", "*.*")],
        )
        if selected:
            self.output_var.set(selected)

    def _append_log(self, text):
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, text.rstrip() + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def _set_running_state(self, running):
        state_idle = tk.DISABLED if running else tk.NORMAL
        for widget in (
            self.add_files_btn,
            self.add_dir_btn,
            self.remove_btn,
            self.clear_btn,
            self.output_entry,
            self.browse_out_btn,
            self.step_spin,
            self.start_btn,
        ):
            widget.config(state=state_idle)
        self.device_combo.config(state=tk.DISABLED if running else "readonly")
        self.stop_btn.config(state=tk.NORMAL if running else tk.DISABLED)
        if running:
            self.open_excel_btn.config(state=tk.DISABLED)

    def _start_processing(self):
        if not self.video_paths:
            messagebox.showwarning("No Input Videos", "Please add at least one video file before starting.")
            return

        try:
            every_n_frames = int(self.frame_step_var.get())
            if every_n_frames < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid Frame Step", "Frame Step must be a positive integer (>= 1).")
            return

        output_path = self.output_var.get().strip()
        if not output_path:
            messagebox.showerror("Invalid Output Path", "Please choose an output Excel file path.")
            return

        for item_id in self.tree.get_children():
            self.tree.delete(item_id)
        self.results.clear()
        self.preview_info_var.set("Processing videos...")
        self.vehicle_img_label.config(image="", text="Processing...")
        self.plate_img_label.config(image="", text="Processing...")
        self._veh_photo = None
        self._plate_photo = None

        self.cancel_event.clear()
        self._set_running_state(True)
        self.progressbar.config(mode="indeterminate")
        self.progressbar.start(12)
        self.status_var.set("Loading models (first run may take a few seconds)...")

        videos_copy = list(self.video_paths)
        device = self.device_var.get()

        self.worker_thread = threading.Thread(
            target=self._run_worker,
            args=(videos_copy, output_path, every_n_frames, device),
            daemon=True,
        )
        self.worker_thread.start()

    def _run_worker(self, video_files, output_path, every_n_frames, device):
        log_stream = _QueueLogStream(self.event_queue, fallback_stream=sys.stdout)
        try:
            with contextlib.redirect_stdout(log_stream):
                models_ready = (
                    self.loaded_device == device
                    and anpr.vehicle_det is not None
                    and anpr.bike_det is not None
                    and anpr.text_det is not None
                    and anpr.text_rec is not None
                )
                if not models_ready:
                    anpr.load_models(device=device)
                    self.loaded_device = device
                else:
                    print(f"Using cached models on {device}.")

                all_unique_plates = {}
                total_videos = len(video_files)
                cancelled = False

                for idx, video in enumerate(video_files, start=1):
                    if self.cancel_event.is_set():
                        cancelled = True
                        break

                    self.event_queue.put((
                        "status",
                        f"Processing video {idx}/{total_videos}: {Path(video).name}...",
                    ))
                    print(f"🎬 Processing [{idx}/{total_videos}] {video}...")
                    t0 = time.time()
                    video_results = anpr.process_video(video, every_n_frames=every_n_frames)
                    elapsed = time.time() - t0
                    print(f"   Finished {Path(video).name} in {elapsed:.1f}s ({len(video_results)} plates).")

                    for item in video_results:
                        plate = item["best_record"]["ocr_text"]
                        if plate not in all_unique_plates:
                            all_unique_plates[plate] = item
                        else:
                            all_unique_plates[plate]["count"] += item["count"]
                            if item["best_record"]["confidence"] > all_unique_plates[plate]["best_record"]["confidence"]:
                                all_unique_plates[plate]["best_record"] = item["best_record"]
                            all_unique_plates[plate]["last_frame"] = item["last_frame"]

                    pct = (idx / total_videos) * 100.0
                    self.event_queue.put((
                        "progress",
                        pct,
                        f"Completed {idx}/{total_videos} video(s) — {len(all_unique_plates)} unique plates so far.",
                    ))

                    if self.cancel_event.is_set():
                        cancelled = True
                        break

                sorted_plates, saved_path = save_excel_report(all_unique_plates, output_path)
                print(f"✅ Excel saved to: {saved_path} ({len(sorted_plates)} unique plates)")
                log_stream.flush()
                self.event_queue.put(("done", sorted_plates, saved_path, cancelled))
        except Exception as exc:
            log_stream.flush()
            self.event_queue.put(("error", str(exc)))

    def _stop_processing(self):
        self.cancel_event.set()
        self.stop_btn.config(state=tk.DISABLED)
        self.status_var.set("Stopping after the current video finishes...")

    def _poll_events(self):
        try:
            while True:
                event = self.event_queue.get_nowait()
                kind = event[0]
                if kind == "log":
                    self._append_log(event[1])
                elif kind == "status":
                    self.status_var.set(event[1])
                elif kind == "progress":
                    _, pct, text = event
                    if str(self.progressbar.cget("mode")) != "determinate":
                        self.progressbar.stop()
                        self.progressbar.config(mode="determinate")
                    self.progressbar["value"] = pct
                    self.status_var.set(text)
                elif kind == "done":
                    _, sorted_plates, saved_path, cancelled = event
                    self._handle_done(sorted_plates, saved_path, cancelled)
                elif kind == "error":
                    _, err_msg = event
                    self._handle_error(err_msg)
        except queue.Empty:
            pass
        self.after(100, self._poll_events)

    def _handle_done(self, sorted_plates, saved_path, cancelled):
        self.progressbar.stop()
        self.progressbar.config(mode="determinate")
        if not cancelled:
            self.progressbar["value"] = 100
        self._set_running_state(False)

        self.results = sorted_plates
        self.last_saved_excel = saved_path
        if saved_path and Path(saved_path).exists():
            self.open_excel_btn.config(state=tk.NORMAL)

        for idx, item in enumerate(sorted_plates):
            r = item["best_record"]
            frame_range = (
                f"{item['first_frame']} - {item['last_frame']}"
                if item["first_frame"] != item["last_frame"]
                else str(item["first_frame"])
            )
            self.tree.insert(
                "",
                tk.END,
                iid=str(idx),
                values=(
                    r["ocr_text"],
                    r.get("vehicle_type", "Vehicle"),
                    f"{r['confidence']:.3f}",
                    item["count"],
                    r["frame"],
                    frame_range,
                    r["video"],
                ),
            )

        if sorted_plates:
            self.tree.selection_set("0")
            self._on_select_result()
        else:
            self.preview_info_var.set("No valid Indian number plates were detected.")
            self.vehicle_img_label.config(image="", text="No plates detected")
            self.plate_img_label.config(image="", text="No plates detected")

        if cancelled:
            self.status_var.set(f"Stopped. Saved {len(sorted_plates)} unique plates to {saved_path}")
        else:
            self.status_var.set(f"Done! Found {len(sorted_plates)} unique plates. Saved to {saved_path}")
            messagebox.showinfo(
                "ANPR Complete",
                f"Detected {len(sorted_plates)} unique vehicle number plates.\n\nExcel saved to:\n{saved_path}",
            )

    def _handle_error(self, err_msg):
        self.progressbar.stop()
        self.progressbar.config(mode="determinate")
        self.progressbar["value"] = 0
        self._set_running_state(False)
        self.status_var.set(f"Error: {err_msg}")
        self._append_log(f"❌ Error: {err_msg}")
        messagebox.showerror("ANPR Error", f"Processing failed:\n\n{err_msg}")

    def _on_select_result(self, _event=None):
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if idx < 0 or idx >= len(self.results):
            return
        item = self.results[idx]
        r = item["best_record"]
        self.preview_info_var.set(
            f"Plate: {r['ocr_text']}  |  Type: {r.get('vehicle_type', 'Vehicle')}  |  "
            f"Conf: {r['confidence']:.3f}  |  Frame: {r['frame']} ({r['video']})"
        )

        self._veh_photo = bgr_to_photoimage(r["vehicle_crop"], 380, 250)
        self.vehicle_img_label.config(image=self._veh_photo, text="")

        self._plate_photo = bgr_to_photoimage(r["crop"], 340, 110)
        self.plate_img_label.config(image=self._plate_photo, text="")

    def _open_excel(self):
        target = self.last_saved_excel or Path(self.output_var.get())
        if Path(target).exists():
            open_path_in_os(target)
        else:
            messagebox.showwarning("File Not Found", f"Excel file does not exist yet:\n{target}")

    def _open_output_folder(self):
        folder = Path(self.output_var.get() or anpr.DEFAULT_OUTPUT_FILE).parent
        folder.mkdir(parents=True, exist_ok=True)
        open_path_in_os(folder)

    def _on_close(self):
        if self.worker_thread is not None and self.worker_thread.is_alive():
            if not messagebox.askyesno("Quit", "Processing is still running. Stop and close the application?"):
                return
            self.cancel_event.set()
        self.destroy()


def main():
    multiprocessing.freeze_support()
    app = ANPRDesktopApp()
    app.mainloop()


if __name__ == "__main__":
    main()
