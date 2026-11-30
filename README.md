# PaddleOCR Indian ANPR Benchmark

An Automatic Number Plate Recognition (ANPR) pipeline built with **PaddleX** and **PaddleOCR** for Indian traffic videos. It detects 4-wheel vehicles and two-wheelers, locates and reads single-line and two-line license plates, validates and normalizes Indian registration numbers, deduplicates detections across frames, and exports an Excel report with embedded high-resolution vehicle and plate thumbnails.

---

## What This App Does

- **Multi-class vehicle detection**: Detects cars, trucks, buses, motorcycles, bicycles, and riders (even when a two-wheeler is partially occluded beneath a seated rider).
- **Single-line & stacked two-line plate OCR**: Reads both standard single-row plates and two-row stacked plates commonly used on Indian motorcycles and commercial vehicles.
- **Indian plate validation & normalization**:
  - Supports standard Indian plates across all 36 States/Union Territories (e.g., `MH03EL8407`, `KL07CD1234`, `DL11BF1339`).
  - Supports Bharat (`BH`) series plates (e.g., `22BH1234AA`).
  - Strips HSRP prefixes (`IND`, `INO`, `1ND`), filters out commercial vehicle slogans/brand names (`GOODS`, `CARRIER`, `TATA`, `HORN`, etc.) and phone numbers, and corrects common OCR character confusions (e.g., `O/0`, `I/1`, `S/5`, `B/8`, `MII`/`NH` → `MH`).
- **Strict deduplication**: Records each unique license plate once while tracking detection count, first/last frame range, and retaining the highest-confidence crop.
- **Formatted Excel output**: Generates an `.xlsx` workbook containing embedded vehicle images (with the detected plate highlighted in a green bounding box), cropped plate images, confidence scores, vehicle type tags, and frame metadata.

---

## How It Works

```text
Video Frame (every Nth frame)
  │
  ├─► 1. Unified Vehicle Detection (extract_unified_detections)
  │      ├── PP-YOLOE-S_vehicle  ──► 4-wheel vehicles (score >= 0.45)
  │      └── PicoDet-S           ──► motorcycles/bicycles + riders (score >= 0.35),
  │                                  plus missed cars/trucks/buses (IoU <= 0.45)
  │
  ├─► 2. Vehicle Cropping & Filtering (process_video)
  │      └── Drops tiny boxes (< 75px vehicles, < 45px motorcycles) and pads crop
  │
  ├─► 3. Text Detection & OCR (extract_plates_from_crop)
  │      ├── PP-OCRv6_medium_det ──► text polygons filtered by position & size
  │      ├── PP-OCRv6_medium_rec ──► text + confidence per polygon
  │      ├── Step A: Accept valid single-line plates (conf >= 0.50)
  │      └── Step B: Pair vertically adjacent boxes for 2-line plates (conf >= 0.50)
  │
  ├─► 4. Indian Plate Normalization (normalize_indian_plate)
  │      └── Cleans HSRP prefixes, filters slogans, disambiguates chars, validates regex
  │
  └─► 5. Deduplication & Excel Export (main, make_high_res_excel_image)
         └── Keeps highest-confidence crop per unique plate and builds .xlsx report
```

### Key Pipeline Details

1. **Two-Wheeler Rider Merging**: `PicoDet-S` detects `motorcycle`/`bicycle` boxes and `person` boxes. Overlapping or directly seated riders are merged into the bike bounding box, and standalone roadway riders (`height >= 90px` in the lower 75% of the frame) are expanded downward to recover occluded scooters/motorcycles.
2. **Spatial Filtering per Vehicle Type**:
   - **4-wheel vehicles (`Vehicle`)**: Restricts text candidates to the lower 60% of the vehicle crop (`rel_y >= 0.40`, width `28px` to `65%` of crop width, height `>= 10px`) to suppress windshield stickers, cab banners, and roof signage.
   - **Two-wheelers (`Motorcycle`)**: Allows text candidates from `rel_y >= 0.05` (width `16px` to `85%` of crop width, height `>= 8px`) to cover handlebar, front apron, mudguard, and rear plate mounts.
3. **Two-Line Plate Pairing**: Valid single-line plates are accepted before pairing so nearby badges (e.g., `HONDA`, `TATA`, `150`) cannot corrupt an intact plate. Unused text regions that are vertically stacked (`-10 <= vertical_gap <= 2.2 * height_top`) and horizontally aligned are concatenated and validated as a combined plate.
4. **High-DPI Excel Thumbnails**: Crops are resized with `cv2.INTER_AREA` to `280px` source height (`SOURCE_IMG_HEIGHT`) at JPEG quality 95 and displayed at `100px` height (`EXCEL_IMG_HEIGHT`) in Excel for crisp rendering.

---

## Requirements & Setup

- **Python**: `3.10` (see `.python-version`)
- **GPU**: NVIDIA GPU with CUDA 12.6 & Driver 550+ (for default `gpu:0` mode; `--device cpu` is also available)

### Installation

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs:
- `paddlepaddle-gpu>=3.0.0` (from the CUDA 12.6 PaddlePaddle index)
- `paddleocr>=3.0.0` and `paddlex>=3.0.0`
- `opencv-python>=4.8.0`, `Pillow>=10.0.0`, `numpy>=1.24.0`
- `openpyxl>=3.1.0`

### Model Weights

`main.py` checks for pre-downloaded local models under `/opt/traffic/models/.paddlex/official_models/`:
- `PP-YOLOE-S_vehicle`
- `PicoDet-S`
- `PP-OCRv6_medium_det`
- `PP-OCRv6_medium_rec`

If those directories do not exist, PaddleX/PaddleOCR falls back to loading the named official models (`PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK` defaults to `"True"`). If `/opt/traffic/offline_env.py` is present, it is imported first automatically.

---

## How to Use

### Basic Examples

```bash
# Process a specific video file
python main.py IOL-1.avi

# Using -i / --input flag
python main.py -i IOL-7.avi

# Process multiple specific videos
python main.py IOL-1.avi IOL-7.avi

# Process all videos inside a directory
python main.py ./sample_videos/

# Custom output Excel file and frame sampling interval
python main.py IOL-1.avi -o ./anpr_benchmark_output/iol1_report.xlsx --every-n-frames 3

# Run on CPU instead of GPU
python main.py IOL-1.avi --device cpu

# Auto-discover videos (checks ./sample_videos first, then current directory)
python main.py
```

### Command-Line Options

| Option | Description | Default |
|---|---|---|
| `inputs` | Positional path(s) to video file(s) or directory(ies) | Searches `./sample_videos`, then `.` |
| `-i`, `--input` | Video file or directory path (repeatable) | — |
| `-o`, `--output` | Output `.xlsx` file path (or existing directory) | `./anpr_benchmark_output/anpr_benchmark_with_images.xlsx` |
| `--every-n-frames` | Sample and process every Nth frame | `6` |
| `--device` | Inference device (`gpu:0`, `cpu`, etc.) | `gpu:0` |
| `-h`, `--help` | Show CLI help message and exit | — |

Supported video extensions when scanning directories: `.mp4`, `.avi`, `.mov`, `.mkv`, `.flv`, `.wmv`.

---

## Desktop GUI & Packaging

Launch the desktop GUI (built with Python's standard `tkinter` and `Pillow`, reusing the pipeline from `main.py`):

```bash
python gui.py
```

### GUI Features
- Add one or more video files or folders via file dialogs (automatically preloads any default videos found in `./sample_videos` or `.`).
- Configure output Excel path, frame step (`--every-n-frames`), and inference device (`gpu:0` or `cpu`).
- Runs inference in a background thread with live activity logs, status updates, and a stop button between videos.
- Inspect detected plates directly in the results table with live **Vehicle Detection** and **Cropped Plate** previews, and open the generated Excel report or output folder in one click.

### Packaging for Customers (PyInstaller)

Because `gui.py` uses `tkinter` (built into Python) and packages already in `requirements.txt`, you can bundle it into a standalone folder distribution with PyInstaller:

```bash
pip install pyinstaller
pyinstaller --noconfirm --windowed --name "IndianANPR" \
  --collect-all paddlex --collect-all paddleocr --collect-all paddle \
  gui.py
```

The distributable application will be created under `dist/IndianANPR/`.

---

## Output

1. **Terminal Summary**: Prints per-video progress, total unique vehicles identified, motorcycle vs. four-wheeler counts, and each recognized plate with detection count, best confidence, and best frame number.
2. **Excel Workbook** (default `./anpr_benchmark_output/anpr_benchmark_with_images.xlsx`, sheet `"Vehicle Number Plates"`), sorted chronologically by first appearance with columns:
   - `Vehicle Image` (cropped vehicle with green bounding box on the plate)
   - `Plate Image` (tight cropped plate)
   - `Video`
   - `Vehicle Type` (`Vehicle` or `Motorcycle`)
   - `Plate Number`
   - `Confidence`
   - `Detection Count`
   - `Best Frame`
   - `Frame Range`
   - `Plate Width (px)`
