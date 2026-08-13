# PneumoScan AI — Pneumonia Detection Web Application

## Documentation

---

## 1. Overview

PneumoScan AI is a Flask-based web application that analyzes chest X-ray images and predicts whether they show signs of **pneumonia** or are **normal**, using a deep learning model built on transfer learning (VGG16).

The application also validates that an uploaded image actually looks like a chest X-ray (rejecting random photos, color images, screenshots, etc.) before running the diagnostic model, and includes the scaffolding for generating a downloadable PDF medical report.

**Core capabilities:**
- Upload a chest X-ray image through a web UI
- Automatic pre-screening to check the image is plausibly a chest X-ray
- Binary classification: `PNEUMONIA` vs `NORMAL`, with a confidence score
- Marketing/landing-style front end (hero section, "how it works", performance metrics with charts, about section)
- PDF medical report generation module (patient info, diagnosis, findings, recommendations, disclaimer)

> ⚠️ This is a student/demo project, not a certified medical device. The generated reports and predictions are for educational/demonstration purposes only and explicitly say so in the disclaimer text baked into the PDF generator.

---

## 2. Project Structure

The uploaded archive is a flat set of files (not yet organized into the `static/`, `templates/`, `utils/`, `config/` folders that `setup.py` expects to create):

```
pneumonia-detection-app-main/
├── app.py                 # Flask application & prediction endpoint (main entry point)
├── pneumonia_model.py      # Training script for the CNN model (VGG16 transfer learning)
├── image_validator.py      # Standalone, more advanced chest X-ray validator class
├── report_generator.py     # PDF medical report generator (ReportLab)
├── helpers.py               # Small utility functions (file handling, validation)
├── config.py                 # App configuration (Dev/Production config classes)
├── setup.py                   # One-time scaffolding script (creates folders, requirements.txt, .gitignore)
├── index.html                  # Single-page frontend (Bootstrap 5 + Chart.js)
├── script.js                    # Frontend logic: upload, fetch('/predict'), render results, PDF download
├── style.css                     # Custom styling for index.html
├── 8.ipynb                        # Jupyter notebook (model training / experimentation)
├── __init__.py                     # Empty — marks the folder as a Python package
└── README.md                        # Existing project README (brief, outdated relative to code)
```

**Note on structure vs. `setup.py`:** `setup.py` is designed to scaffold a conventional Flask layout (`static/css`, `static/js`, `templates/`, `uploads/`, `models/`, `utils/`, `config/`, `tests/`, `logs/`) and to generate `requirements.txt` and `.gitignore`. The files delivered in this archive are **not yet placed into that structure** — `index.html` should live in `templates/`, `script.js`/`style.css` in `static/js` and `static/css`, and `app.py` expects `render_template('index.html')` to find it under `templates/`. To run the app as-is, either run `setup.py` first and move files into place, or adjust `app.py`'s Flask app to point at the current flat layout.

---

## 3. Architecture & Request Flow

```
Browser (index.html + script.js)
        │  user fills patient form + selects image
        │  POST /predict  (multipart/form-data: image, patient_name, patient_age, ...)
        ▼
Flask app (app.py)
        │
        ├─ 1. Validate file exists & extension (png/jpg/jpeg/gif)
        ├─ 2. Load image → convert to RGB → normalize to [0,1]
        ├─ 3. is_chest_xray() heuristic check
        │        │
        │        ├─ NOT an X-ray → return 400 with NOT_A_CHEST_XRAY error
        │        └─ Looks like an X-ray → continue
        ├─ 4. Convert image to grayscale, resize to 150×150
        ├─ 5. model.predict() → sigmoid output (0–1)
        ├─ 6. Threshold at 0.5 → "PNEUMONIA" or "NORMAL" + confidence %
        └─ 7. Return JSON { result, confidence }
        ▼
Browser renders result, confidence meter, patient summary,
and offers a "Download Medical Report (PDF)" button
```

The **PDF report generation** and **X-ray validation badge / patient_info echo** are wired up on the *frontend* (`script.js` expects `data.patient_info`, `data.xray_validation`, and `data.pdf_path` in the `/predict` response, and calls `GET /download-report/<pdf_path>`), but the current `/predict` route in `app.py` **does not yet** return those fields or call `report_generator.py`, and there is **no `/download-report` route defined**. See [Section 8 — Known Gaps](#8-known-gaps--things-to-fix-before-this-works-end-to-end) for what needs to be connected.

---

## 4. Component Reference

### 4.1 `app.py` — Flask application

The main entry point. Responsibilities:

| Function / Route | Purpose |
|---|---|
| `grayscale_to_rgb(x)` | Custom Keras function (registered as a custom object) that repeats a single grayscale channel 3× so a grayscale image can be fed into a model built on VGG16 (which expects 3-channel RGB input). |
| `load_model('pneumonia_model.h5', ...)` | Loads the trained Keras/TensorFlow model at startup. If loading fails, `model` is set to `None` and predictions will return a 500 error. |
| `allowed_file(filename)` | Restricts uploads to `png`, `jpg`, `jpeg`, `gif`. |
| `extract_features(img_array)` | Computes a battery of hand-crafted image features: intensity statistics, histogram entropy, GLCM texture features (contrast, dissimilarity, homogeneity, energy, correlation), Sobel edge statistics, and left/right/middle lung-region intensity symmetry. |
| `is_chest_xray(img_array, threshold=0.6)` | A **weighted heuristic scorer** (not a trained classifier) that uses the extracted features to decide if an image is plausibly a chest X-ray — checking grayscale-ness, typical brightness range, contrast, and bilateral (left/right) symmetry. Returns `(is_xray: bool, confidence: float 0–1, reason: str)`. |
| `GET /` | Renders `index.html`. |
| `POST /predict` | Main prediction endpoint (see flow diagram above). |
| `errorhandler(413)` | Returns a JSON error when the uploaded file exceeds `MAX_CONTENT_LENGTH` (5 MB). |
| `errorhandler(500)` / `errorhandler(404)` | Generic JSON error handlers. |

App configuration is set directly in `app.py` (`SECRET_KEY`, `MAX_CONTENT_LENGTH`) rather than importing `config.py`'s `Config` classes — the two aren't currently wired together.

### 4.2 `image_validator.py` — `ImageValidator` class

A more thorough, class-based alternative to the `is_chest_xray()` function in `app.py`. **It is not currently imported or used by `app.py`** — the app uses its own simpler inline heuristic instead. It exists as a separate/parallel implementation.

- `quick_validate(img)` — fast pre-checks: rejects true-color images, images smaller than 100×100 or larger than 5000×5000, and images with an aspect ratio outside 0.5–2.0.
- `is_chest_xray(image_array)` — a weighted multi-factor scorer (grayscale-ness, aspect ratio, size, contrast/histogram spread via OpenCV, Canny edge density, and HSV saturation) that produces a 0–100 confidence score and a human-readable list of pass/fail reasons. A score ≥ 75 is treated as valid, 60–75 as "possible but unusual," and below 60 as invalid.

Uses `opencv-python` (`cv2`) directly, unlike the `scikit-image`-based version in `app.py`.

### 4.3 `pneumonia_model.py` — model training script

A standalone script (not imported by the web app at runtime) documenting how `pneumonia_model.h5` is produced:

1. **Data**: expects a `chest_xray` dataset directory (with `train/`, `val/`, `test/` subfolders, each containing `PNEUMONIA`/`NORMAL` class folders) — path is hardcoded to `E:/clg/archive/chest_xray`, i.e. specific to the original author's machine and must be changed to retrain.
2. **Augmentation**: rotation, width/height shift, shear, zoom, horizontal flip via `ImageDataGenerator`.
3. **Class imbalance**: computes balanced class weights via `sklearn.utils.class_weight`.
4. **Model**: `VGG16` (ImageNet weights, no top) with a `Lambda(grayscale_to_rgb)` input layer, followed by `Flatten → Dense(256, relu) → Dropout(0.5) → Dense(1, sigmoid)`.
5. **Training in two phases**:
   - Phase 1: base VGG16 frozen, `Adam(lr=1e-4)`, up to 15 epochs.
   - Phase 2 (fine-tuning): last 4 VGG16 layers unfrozen, `Adam(lr=1e-5)`, up to 10 epochs.
   - `ReduceLROnPlateau` and `EarlyStopping` (on `val_loss`) are used in both phases.
6. **Output**: saves `pneumonia_model.h5` and prints test accuracy/precision/recall.

Input images are resized to 150×150 and loaded in `grayscale` color mode (1 channel) — matching how `app.py` preprocesses images at inference time.

### 4.4 `report_generator.py` — `PneumoniaReportGenerator` class

Builds a PDF medical report using **ReportLab**. Instantiated once as a module-level singleton: `report_gen = PneumoniaReportGenerator()`.

- `create_patient_info_table(patient_info)` — table with name, age, ID, gender, report date/time, referring physician.
- `create_diagnosis_section(prediction_result, confidence)` — headline diagnosis (color-coded red for pneumonia, green for normal) and confidence line.
- `create_clinical_findings(prediction_result, confidence)` — a canned list of clinical-sounding findings text that differs depending on whether the result is positive or negative (e.g. "Presence of pulmonary infiltrates/consolidation observed" vs. "Clear lung fields with normal pulmonary markings"). **These are templated/simulated findings, not derived from actual image analysis beyond the binary prediction.**
- `create_recommendations(prediction_result)` — canned recommendation lists (e.g. urgent referral + CBC + follow-up X-ray for a positive result; routine care + vaccination review for a negative result).
- `add_header_footer(canvas, doc)` — draws a title header and a "Generated on <timestamp> / Page N" footer on every page.
- `generate_report(patient_info, prediction_result, confidence, image_data=None, output_path=None)` — assembles all of the above plus an embedded X-ray image (if a base64 image string is supplied) and a disclaimer paragraph, and writes the PDF to `static/reports/pneumonia_report_<patient_id>_<timestamp>.pdf` by default. Returns the output path.

This module is imported by `app.py` at startup (`from report_generator import report_gen`) but its `generate_report()` method is **never actually called** from the `/predict` route currently.

### 4.5 `helpers.py` — utility functions

- `allowed_file(filename, allowed_extensions=None)` — same extension check as in `app.py`, duplicated here for reuse.
- `save_uploaded_file(file, upload_folder='uploads')` — saves an uploaded file under a randomized temp filename.
- `cleanup_file(file_path)` — deletes a temp file, logging errors.
- `image_to_base64(img)` — encodes a PIL image as a base64 JPEG string.
- `validate_patient_data(patient_data)` — validates a patient name (≥2 chars) and age (integer 1–120), returning a list of error strings.

None of these helpers are currently imported/used by `app.py` — the equivalent logic (extension check, patient age/name validation) is instead re-implemented inline in `script.js` on the frontend.

### 4.6 `config.py` — configuration classes

Defines `Config` (base), `DevelopmentConfig`, and `ProductionConfig`, plus a `config` dict for looking configs up by name (`'development'`, `'production'`, `'default'`). Includes `APP_NAME = "PneumoScan AI"`, `APP_VERSION = "1.0.0"`, upload/model/report paths, and session lifetime. **Not currently imported by `app.py`** — `app.py` sets its config values directly instead of via `app.config.from_object(config['development'])`.

### 4.7 `setup.py`

A one-off setup script (has a stray typo line `seup.py` at the top, harmless since it's not valid Python and would error if run as-is before the actual imports — this line should be removed). Once fixed, running it would:
- Create the conventional folder structure (`static/`, `templates/`, `uploads/`, `models/`, `utils/`, `config/`, `tests/`, `logs/`, etc.)
- Write a `requirements.txt` with pinned versions (Flask 2.3.3, TensorFlow 2.13.0, Pillow 10.0.0, ReportLab 4.0.4, NumPy 1.24.3) — **note this list is incomplete**: `opencv-python`, `scikit-image`, and `pandas`, all imported in `app.py`, are missing.
- Write a `.gitignore`
- Attempt to `pip install -r requirements.txt`

### 4.8 `index.html`, `script.js`, `style.css` — frontend

A single-page Bootstrap 5 site with:
- Sticky navbar with smooth-scroll anchor links
- Hero section
- An **upload section** (`#upload`) with a patient-info form (name, age, gender, ID, physician) and an image upload field with live preview
- A **"how it works"** explainer section
- A **performance/metrics** section rendering charts via Chart.js (`#performancePieChart`, `#confusionMatrixChart`) — these appear to show static/illustrative model performance figures rather than being wired to live data from the backend
- An **about** section

`script.js` handles:
- Image preview on file selection
- Client-side validation of patient name/age before submit
- `POST /predict` via `fetch`, with loading-state UI
- Rendering the result (result label, confidence bar, patient summary, X-ray validation badge, PDF download button, and a contextual advisory message)
- A dedicated error UI (`showXRayValidationError`) for the `NOT_A_CHEST_XRAY` case
- A generic `showError` for other failures

### 4.9 `8.ipynb`

A Jupyter notebook (~600 KB), presumably containing the original model training / experimentation work referenced by `pneumonia_model.py`. Not required to run the web app.

---

## 5. Setup & Running the App

> These steps assume you'll reorganize the files into the structure `app.py` expects (`templates/index.html`, `static/js/script.js`, `static/css/style.css`) and supply a trained `pneumonia_model.h5` file, since neither is included in this archive.

1. **Create the folder structure and base requirements file:**
   ```bash
   python setup.py
   ```
   (Remove the stray first line `seup.py` from `setup.py` before running, and add `opencv-python`, `scikit-image`, and `pandas` to the generated `requirements.txt`.)

2. **Move files into place:**
   ```
   templates/index.html
   static/js/script.js
   static/css/style.css
   ```
   and keep `app.py`, `config.py`, `helpers.py`, `image_validator.py`, `report_generator.py`, `pneumonia_model.py` at the project root (or adjust imports accordingly).

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Provide a trained model file** named `pneumonia_model.h5` in the project root (train one with `pneumonia_model.py` against your own dataset, or supply a pre-trained file).

5. **Run the app:**
   ```bash
   python app.py
   ```
   The app starts in debug mode on `http://0.0.0.0:5000` and creates `uploads/`, `static/reports/`, and `logs/` folders on startup if they don't exist.

6. **Open** `http://127.0.0.1:5000` in a browser.

---

## 6. API Reference

### `GET /`
Renders the main page (`index.html`).

### `POST /predict`

**Request:** `multipart/form-data`
| Field | Required | Notes |
|---|---|---|
| `image` | Yes | png/jpg/jpeg/gif, ≤ 5 MB |
| `patient_name`, `patient_age`, `patient_id`, `patient_gender`, `patient_physician` | Sent by the frontend | Currently **read by the frontend only** — `app.py`'s `/predict` handler does not read or use these form fields at all today. |

**Success response** (`200`):
```json
{
  "result": "PNEUMONIA",
  "confidence": "87.42"
}
```

**Rejected — not a chest X-ray** (`400`):
```json
{
  "error": "NOT_A_CHEST_XRAY",
  "message": "The uploaded image does not appear to be a chest X-ray",
  "confidence": "42.0",
  "reason": "Color image detected (not typical X-ray), Unusual brightness for X-ray, ..."
}
```

**Other errors:**
| Status | Condition |
|---|---|
| `400` | No file selected, or disallowed file extension |
| `413` | File exceeds 5 MB |
| `500` | Model not loaded, or an unhandled exception during prediction |
| `404` | Unknown endpoint |

---

## 7. Machine Learning Model

| Aspect | Detail |
|---|---|
| Architecture | VGG16 (ImageNet-pretrained, frozen initially) + `Flatten → Dense(256, ReLU) → Dropout(0.5) → Dense(1, Sigmoid)` |
| Input | 150×150 grayscale image, converted to pseudo-RGB via channel repetition |
| Output | Single sigmoid unit — probability of `PNEUMONIA`; `> 0.5` is classified as pneumonia |
| Training strategy | Frozen-backbone training, then fine-tuning of VGG16's last 4 layers at a lower learning rate |
| Class imbalance handling | Balanced class weights computed from the training set |
| Regularization / stability | `Dropout(0.5)`, `EarlyStopping`, `ReduceLROnPlateau` |
| Reported metrics tracked | Accuracy, Precision, Recall (printed at the end of training; no fixed numbers are hardcoded elsewhere in the app — the charts on the landing page appear to use illustrative figures) |

---

## 8. Known Gaps — things to fix before this works end-to-end

These aren't necessarily bugs to "report" so much as unfinished wiring between pieces that were clearly built to work together:

1. **Missing model file.** `pneumonia_model.h5` is not included in the archive; the app will start with `model = None` and every `/predict` call will fail with a 500 until a trained model is added.
2. **Frontend/backend response mismatch.** `script.js` expects `data.patient_info`, `data.xray_validation`, and `data.pdf_path` in the `/predict` JSON response, but `app.py` only returns `result` and `confidence`. As a result the patient summary block, the X-ray validation badge, and the PDF download button will render with `undefined` values or silently fail.
3. **No `/download-report/<path>` route.** `script.js` calls this endpoint when "Download Medical Report (PDF)" is clicked; it is not defined anywhere in `app.py`, and `report_generator.py`'s `generate_report()` is never invoked from the prediction flow.
4. **Two parallel X-ray validators.** `app.py` has its own inline `is_chest_xray()` heuristic; `image_validator.py`'s more thorough `ImageValidator` class is unused. Worth consolidating on one.
5. **`config.py` and `helpers.py` aren't wired in.** `app.py` re-implements config values and helper logic inline instead of importing them.
6. **File layout mismatch.** `index.html`, `script.js`, and `style.css` are at the project root, but `render_template`/Flask's static file conventions expect `templates/` and `static/` subfolders.
7. **`requirements.txt` (as generated by `setup.py`) is incomplete** — missing `opencv-python`, `scikit-image`, and `pandas`, all of which `app.py` imports directly.
8. **Hardcoded local training data path** in `pneumonia_model.py` (`E:/clg/archive/chest_xray`) will need to be changed by anyone retraining the model.
9. **`setup.py` has a stray literal line `seup.py`** at the very top of the file (outside of any string/comment), which will raise a `NameError` if the file is run as-is.

---

## 9. Suggested Next Steps

- Wire `/predict` to call `report_gen.generate_report(...)`, save the PDF into `static/reports/`, and return its relative path as `pdf_path` in the JSON response.
- Add a `GET /download-report/<path:filename>` route using Flask's `send_from_directory` to serve generated PDFs.
- Have `/predict` read the `patient_*` form fields and echo them back as `patient_info` in the response.
- Decide between the two X-ray validators and remove the redundant one.
- Reorganize files into `templates/` / `static/` and load configuration from `config.py`.
- Regenerate `requirements.txt` with the full, correct dependency list.