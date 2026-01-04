# Fawkes Improved

**Privacy-preserving photo protection against facial recognition and dating app detection systems.**

Fawkes adds invisible perturbations to your photos that prevent facial recognition systems from identifying you, while bypassing platform detection mechanisms used by apps like Hinge, Tinder, and Bumble.

## Features

### Core Protection
- **Facial Recognition Protection** - Adversarial perturbations that fool ArcFace, FaceNet, and other embedding models
- **Perceptual Hash Bypass** - Defeats dHash, pHash, and PDQ (Facebook's hash) detection
- **JPEG Compression Resistant** - Perturbations survive platform image compression
- **EoT (Expectation over Transformations)** - Robust against crop, resize, rotation

### Anti-Detection
- **Reality Defender Evasion** - Adds realistic camera artifacts to evade AI-generated image detectors
- **Metadata Manipulation** - Randomize or strip EXIF data to appear as natural camera photos

---

## Installation

```bash
git clone https://github.com/soontobemil/fawkes-improved.git
cd fawkes-improved
pip install -r requirements.txt
```

### Dependencies
- Python 3.8+
- TensorFlow 2.x
- NumPy, Pillow, piexif

---

## Quick Start

### GUI (Recommended)
```bash
python fawkes_gui.py
```

### Command Line
```bash
python -m fawkes.protection -d /path/to/images -m platform
```

---

## Protection Modes

| Mode | Description | Use Case |
|------|-------------|----------|
| `low` | Minimal perturbation, fastest | Quick tests |
| `mid` | Balanced speed and protection | General use |
| `high` | Stronger perturbations | Important photos |
| `platform` | **Recommended** - All bypass features | Dating apps |
| `max` | Maximum protection | Maximum privacy |

---

## Anti-AI Detection Levels

| Level | What It Adds |
|-------|--------------|
| `none` | Nothing |
| `low` | Sensor noise, light vignetting |
| `medium` | + Chromatic aberration, film grain |
| `high` | + CFA artifacts, JPEG blocks |

---

## Metadata Options

| Option | Description |
|--------|-------------|
| `--randomize-metadata` | Fake camera EXIF data |
| `--strip-metadata` | Remove all metadata |
| `--metadata-phone-type` | `iphone`, `samsung`, `google`, `oneplus`, `random` |

---

## Platform Coverage (Hinge/Match Group)

| Detection System | Status |
|-----------------|--------|
| Perceptual hashing | ✅ Bypassed |
| PDQ hash (Meta) | ✅ Bypassed |
| Facial embeddings | ✅ Protected |
| JPEG compression | ✅ Robust |
| Reality Defender | ✅ Evaded |
| EXIF analysis | ✅ Handled |

---

## Credits

Based on [Fawkes](https://github.com/Shawn-Shan/fawkes) by SAND Lab, University of Chicago.

## License

MIT License
