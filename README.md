# License Plate Detection System

An automated license plate recognition and vehicle inspection system powered by OpenCV, Canny edge detection, custom Haar cascades, and contour-based OCR analysis. Supports live webcam streams, uploaded images, and video feeds via a Flask web application or command-line interface.

---

## Features

- **Multi-Source Detection**: Detect plates from live camera feeds, recorded videos, or static images.
- **Robust OCR Engine**: Character template matching, state-code heuristics, and contour-based text segmentation.
- **Modern Web Dashboard**: Single-page responsive interface with live camera preview, upload controls, and instant visual verification.
- **Deterministic Candidate Fallback**: Retains the highest-scoring candidate even when plates have partial occlusion or poor lighting.
- **Automated Artifact Generation**: Saves annotated full frames, tight plate crops, and extracted text files under `outputs/`.
- **API Ready**: RESTful endpoints compatible with web and mobile applications (React Native / Flutter).

---

## Screenshots

### 1. Dashboard Overview
![Dashboard Overview](docs/images/01-dashboard-overview.png)
*Clean interface with intuitive controls for file upload, demo media toggles, and live camera streaming.*

---

### 2. Static Image Plate Detection
![Image Detection Result](docs/images/02-image-detection-result.png)
*Successful recognition with bounding box annotation, extracted plate crop, and parsed alphanumeric text.*

---

### 3. Video Stream Plate Detection
![Video Detection Result](docs/images/03-video-detection-result.png)
*Frame-by-frame analysis with automated tracking, candidate scoring, and final plate isolation.*

---

### 4. Real-Time Camera Panel
![Real-Time Camera](docs/images/04-realtime-camera-panel.png)
*Direct webcam integration with configurable minimum plate area and live MJPEG streaming.*

---

### 5. Upload & Configuration
![Upload Configuration](docs/images/05-upload-configuration.png)
*Upload custom media or toggle bundled sample assets with instant execution.*

---

## Setup

### Prerequisites
- Python 3.9+ (Python 3.11 recommended)
- Git

### Installation

```bash
# Clone the repository
git clone https://github.com/nayanaastakar/License-Plate-Detection-System.git
cd License-Plate-Detection-System

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\activate   # On Linux/macOS: source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Web Application

Start the Flask development server:

```bash
python web_app.py
```

Open your browser at `http://127.0.0.1:5050`.

- Toggle **"Use Demo Image"** or **"Use Demo Video"** to test immediately with bundled sample files.
- Or upload your own `.jpg`, `.png`, or `.mp4` file.
- Results appear in the **Saved output** section with the extracted plate text, full annotated frame, and plate crop.

### Command Line Interface

**Webcam feed:**
```bash
python Number_plate_detection.py
```

**Static image:**
```bash
python Number_plate_detection.py --image path/to/car.jpg
```

**Video file:**
```bash
python Number_plate_detection.py --video path/to/traffic.mp4
```

- Press **`S`** to manually save the current detected plate crop to `detected_plates/`.
- Press **`Esc`** or **`Q`** to exit.

---

## Testing

Run the automated test suite with pytest:

```bash
pytest -v
```

All 6 automated tests verify index routing, default image/video detection, file uploads, live camera endpoints, and invalid file rejection.

---

## Project Structure

```
License-Plate-Detection-System/
├── docs/
│   └── images/                # Application screenshots
│       ├── 01-dashboard-overview.png
│       ├── 02-image-detection-result.png
│       ├── 03-video-detection-result.png
│       ├── 04-realtime-camera-panel.png
│       └── 05-upload-configuration.png
├── model/
│   └── haarcascade_russian_plate_number.xml
├── samples/                   # Bundled sample media
│   ├── img_car.jpg
│   └── video.mp4
├── static/
│   ├── app.js
│   └── style.css
├── templates/
│   └── index.html
├── tests/
│   └── test_web_app.py        # Pytest test suite
├── Number_plate_detection.py  # Core detection logic & CLI
├── web_app.py                 # Flask web application & REST API
├── requirements.txt
└── README.md
```

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.
