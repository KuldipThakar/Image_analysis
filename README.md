# Image Analysis Software

This project provides a command-line image analysis tool that reads:
- Common image formats: PNG, JPG, JPEG, BMP, TIFF, WEBP
- Medical DICOM images (`.dcm`) for X-ray workflows

It computes parameters such as:
- Noise: `noise_sigma_est`, `noise_residual_std`
- Sharpness: `laplacian_variance`, `tenengrad_sharpness`, `blur_index`
- Edge density: `edge_density`
- SSIM: `ssim_vs_reference` (when `--reference` is provided)
- Texture/statistics: entropy, SNR, Michelson & RMS contrast, GLCM metrics

All results are exported to Excel (`.xlsx`) with:
- `analysis` sheet: one row per image
- `summary` sheet: total/processed/failed counts
- `failures` sheet: per-file errors (only if failures occur)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Analyze one image:

```bash
python3 image_analysis.py /path/to/image.png --output report.xlsx
```

Analyze a folder recursively:

```bash
python3 image_analysis.py /path/to/images --recursive --output report.xlsx
```

Analyze with an SSIM reference image:

```bash
python3 image_analysis.py /path/to/images --recursive --reference /path/to/reference.png --output report.xlsx
```

Strict mode (stop on first bad file):

```bash
python3 image_analysis.py /path/to/images --recursive --fail-fast --output report.xlsx
```
