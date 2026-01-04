# Fawkes Platform Mode - Hinge/Match Group Bypass

## Overview

Platform mode (`--mode platform`) enables all robustness features designed to bypass detection systems used by modern dating platforms like Hinge and Match Group.

## Detection Systems Addressed

### 1. Perceptual Hash Bypass (dHash/pHash/PDQ)
- **File**: `perceptual_hash.py`
- **CLI**: `--hash-weight 100 --min-hash-distance 10`
- **What it does**: Modifies image to have different perceptual hashes while maintaining visual similarity
- **Hashes supported**: dHash, pHash, aHash, PDQ (Facebook's 256-bit hash)

### 2. Facial Embedding Protection
- **File**: `differentiator.py` (core Fawkes)
- **What it does**: Adds adversarial perturbations that cause face recognition models to produce different embeddings
- **Models targeted**: ArcFace, CosFace, FaceNet-style extractors

### 3. JPEG Compression Robustness
- **File**: `jpeg_approx.py`
- **CLI**: `--jpeg-quality 75`
- **What it does**: Optimizes perturbations to survive JPEG compression (platforms compress uploaded images)
- **Features**: Differentiable JPEG simulation, DCT-domain perturbations

### 4. Expectation over Transformations (EoT)
- **File**: `transforms.py`
- **CLI**: `--eot-samples 4`
- **What it does**: Optimizes perturbations over random transforms to survive platform processing
- **Transforms**: Random crop, resize, rotation, brightness, contrast, JPEG quality

### 5. Anti-AI Detection (Reality Defender Evasion)
- **File**: `anti_detection.py`
- **CLI**: `--anti-detection medium --anti-detection-weight 10`
- **What it does**: Adds realistic camera artifacts to evade AI-generated image detectors
- **Artifacts added**: Sensor noise, vignetting, chromatic aberration, film grain, CFA demosaicing, JPEG block artifacts

### 6. EXIF Metadata Manipulation
- **File**: `metadata.py`
- **CLI**: `--randomize-metadata --metadata-phone-type iphone`
- **What it does**: Replaces metadata to appear as natural camera photo
- **Supported phones**: iPhone 15/14/13/12, Samsung Galaxy S24/S23/S22/S21, Google Pixel 8/7/6, OnePlus 12/11/10

### 7. LPIPS Perceptual Quality
- **File**: `lpips_loss.py`
- **CLI**: `--lpips-weight 0.5`
- **What it does**: Uses VGG-based perceptual loss to ensure perturbations are imperceptible

## Usage

### Basic Platform Mode
```bash
python -m fawkes.protection -d /path/to/images -m platform
```

This automatically enables:
- Hash bypass (weight=100)
- JPEG robustness (quality=75)
- EoT (samples=4)
- LPIPS (weight=0.5)
- Anti-AI detection (medium)
- Metadata randomization

### Custom Configuration
```bash
python -m fawkes.protection -d /path/to/images -m platform \
    --hash-weight 150 \
    --jpeg-quality 80 \
    --eot-samples 6 \
    --anti-detection high \
    --metadata-phone-type samsung
```

### Maximum Protection
```bash
python -m fawkes.protection -d /path/to/images -m max \
    --hash-weight 200 \
    --anti-detection high \
    --anti-detection-weight 15
```

## Technical Details

### How Hash Bypass Works
The perceptual hash bypass uses differentiable approximations of standard hash algorithms:
- Sigmoid soft-threshold instead of hard comparison
- Temperature parameter controls sharpness
- Loss encourages minimum Hamming distance from original hash

### How JPEG Robustness Works
- Full differentiable JPEG pipeline: RGB→YCbCr→DCT→Quantize→IDCT→YCbCr→RGB
- Straight-through estimator for quantization gradients
- DCT-domain perturbations focus on low-frequency components that survive compression

### How Anti-AI Detection Works
AI-generated image detectors look for:
- Too-smooth gradients (no sensor noise)
- Perfect textures (no CFA artifacts)
- Missing lens effects (no vignetting/chromatic aberration)

The anti-detection module adds these natural camera artifacts to fool detectors.

## Match Group Detection Stack (Research-Based)

Based on public information, Match Group (Hinge, Tinder, Match, etc.) uses:
1. **FaceTec** - 3D FaceMap/liveness for verification
2. **Reality Defender** - AI-generated content detection
3. **Perceptual hashing** - Banned content detection
4. **OpenAI integration** - Profile analysis (GPT-4V)
5. **Standard face recognition** - ArcFace/FaceNet-style embeddings

Platform mode addresses items 2-5. FaceTec 3D liveness requires real-time video and cannot be bypassed with photo manipulation.

## File Structure

```
fawkes/
├── protection.py          # Main CLI interface
├── differentiator.py      # Core optimization loop
├── perceptual_hash.py     # Hash bypass (NEW)
├── jpeg_approx.py         # JPEG robustness (NEW)
├── transforms.py          # EoT transforms (NEW)
├── lpips_loss.py          # Perceptual loss (NEW)
├── anti_detection.py      # Reality Defender evasion (NEW)
├── metadata.py            # EXIF manipulation (NEW)
└── utils.py               # Utilities + model registry
```
