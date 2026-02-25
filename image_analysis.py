#!/usr/bin/env python3
"""Image quality and feature analysis CLI.

- Supports common image formats (PNG/JPG/BMP/TIFF/WEBP) and DICOM (.dcm) for X-ray workflows.
- Computes noise, sharpness, edge, Laplacian, SSIM and texture metrics.
- Exports results to Excel (.xlsx).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
import pydicom
from pydicom.pixel_data_handlers.util import apply_modality_lut
from skimage import exposure
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import sobel
from skimage.measure import shannon_entropy
from skimage.metrics import structural_similarity
from skimage.restoration import estimate_sigma

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".dcm",
}


@dataclass
class AnalysisResult:
    path: str
    file_type: str
    width: int
    height: int
    channels: int
    mean_intensity: float
    median_intensity: float
    std_intensity: float
    min_intensity: float
    max_intensity: float
    dynamic_range: float
    entropy: float
    snr_db: float
    michelson_contrast: float
    rms_contrast: float
    edge_density: float
    tenengrad_sharpness: float
    laplacian_variance: float
    blur_index: float
    noise_sigma_est: float
    noise_residual_std: float
    glcm_contrast: float
    glcm_homogeneity: float
    glcm_energy: float
    glcm_correlation: float
    clahe_mean_intensity: float
    ssim_vs_reference: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze image quality/noise/sharpness metrics and export to Excel."
    )
    parser.add_argument("input", help="Image file or directory path.")
    parser.add_argument(
        "--output",
        default="image_analysis_report.xlsx",
        help="Output Excel file path (default: image_analysis_report.xlsx).",
    )
    parser.add_argument(
        "--reference",
        default=None,
        help="Optional reference image used to compute SSIM for each image.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan the input directory.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately when a file fails to process.",
    )
    return parser.parse_args()


def collect_images(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        return [path]

    pattern = "**/*" if recursive else "*"
    images = [p for p in path.glob(pattern) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    return sorted(images)


def _load_dicom_grayscale(image_path: Path) -> tuple[np.ndarray, int, int, int]:
    ds = pydicom.dcmread(str(image_path), force=True)
    if not hasattr(ds, "pixel_array"):
        raise ValueError(f"DICOM file has no pixel data: {image_path}")

    arr = ds.pixel_array
    arr = apply_modality_lut(arr, ds).astype(np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]

    # Prefer MONOCHROME2; invert MONOCHROME1 for consistent brightness interpretation.
    photo = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    if photo == "MONOCHROME1":
        arr = np.max(arr) - arr

    h, w = arr.shape
    return arr, w, h, 1


def load_grayscale(image_path: Path) -> tuple[np.ndarray, int, int, int]:
    if image_path.suffix.lower() == ".dcm":
        return _load_dicom_grayscale(image_path)

    color = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if color is None:
        raise ValueError(f"Could not read image: {image_path}")

    if color.ndim == 2:
        gray = color
        channels = 1
    else:
        channels = int(color.shape[2])
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

    gray = gray.astype(np.float32)
    h, w = gray.shape
    return gray, w, h, channels


def _safe_db(signal: float, noise: float) -> float:
    if noise <= 0:
        return float("inf")
    return float(20 * np.log10(signal / noise)) if signal > 0 else float("-inf")


def _metrics_from_gray(gray: np.ndarray) -> dict[str, float]:
    mean_val = float(np.mean(gray))
    median_val = float(np.median(gray))
    std_val = float(np.std(gray))
    min_val = float(np.min(gray))
    max_val = float(np.max(gray))
    dynamic_range = float(max_val - min_val)

    entropy = float(shannon_entropy(gray))

    sobel_map = sobel(gray)
    tenengrad = float(np.mean(sobel_map**2))

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(laplacian.var())

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    high_freq = gray - blurred
    blur_index = float(np.std(blurred) / (np.std(high_freq) + 1e-8))

    scaled = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    edges = cv2.Canny(scaled, threshold1=60, threshold2=180)
    edge_density = float(np.count_nonzero(edges) / edges.size)

    sigma_est = float(estimate_sigma(gray, channel_axis=None, average_sigmas=True))
    residual = gray - cv2.GaussianBlur(gray, (3, 3), 0)
    residual_std = float(np.std(residual))

    rms_contrast = float(std_val / (mean_val + 1e-8))
    michelson = float((max_val - min_val) / (max_val + min_val + 1e-8))
    snr_db = _safe_db(mean_val, residual_std + 1e-8)

    quantized = exposure.rescale_intensity(gray, out_range=(0, 255)).astype(np.uint8)
    glcm = graycomatrix(quantized, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    glcm_contrast = float(graycoprops(glcm, "contrast")[0, 0])
    glcm_homogeneity = float(graycoprops(glcm, "homogeneity")[0, 0])
    glcm_energy = float(graycoprops(glcm, "energy")[0, 0])
    glcm_correlation = float(graycoprops(glcm, "correlation")[0, 0])

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(quantized)
    clahe_mean = float(np.mean(clahe_img))

    return {
        "mean_intensity": mean_val,
        "median_intensity": median_val,
        "std_intensity": std_val,
        "min_intensity": min_val,
        "max_intensity": max_val,
        "dynamic_range": dynamic_range,
        "entropy": entropy,
        "snr_db": snr_db,
        "michelson_contrast": michelson,
        "rms_contrast": rms_contrast,
        "edge_density": edge_density,
        "tenengrad_sharpness": tenengrad,
        "laplacian_variance": lap_var,
        "blur_index": blur_index,
        "noise_sigma_est": sigma_est,
        "noise_residual_std": residual_std,
        "glcm_contrast": glcm_contrast,
        "glcm_homogeneity": glcm_homogeneity,
        "glcm_energy": glcm_energy,
        "glcm_correlation": glcm_correlation,
        "clahe_mean_intensity": clahe_mean,
    }


def analyze_image(image_path: Path, reference_gray: np.ndarray | None) -> AnalysisResult:
    gray, width, height, channels = load_grayscale(image_path)
    metrics = _metrics_from_gray(gray)

    ssim_value: float | None = None
    if reference_gray is not None:
        ref = cv2.resize(reference_gray, (width, height), interpolation=cv2.INTER_AREA)
        data_range = float(np.max(ref) - np.min(ref))
        data_range = data_range if data_range > 0 else 1.0
        ssim_value = float(structural_similarity(gray, ref, data_range=data_range))

    return AnalysisResult(
        path=str(image_path),
        file_type=image_path.suffix.lower().lstrip("."),
        width=width,
        height=height,
        channels=channels,
        ssim_vs_reference=ssim_value,
        **metrics,
    )


def to_dataframe(results: Iterable[AnalysisResult]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in results])


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    images = collect_images(input_path, recursive=args.recursive)
    if not images:
        raise FileNotFoundError(
            "No supported images found. Supported formats: " + ", ".join(sorted(SUPPORTED_EXTENSIONS))
        )

    reference_gray = None
    if args.reference:
        reference_gray, _, _, _ = load_grayscale(Path(args.reference).expanduser().resolve())

    results: list[AnalysisResult] = []
    failed: list[tuple[str, str]] = []
    for image_path in images:
        try:
            results.append(analyze_image(image_path, reference_gray))
        except Exception as exc:  # per-file isolation is intentional for batch jobs
            if args.fail_fast:
                raise
            failed.append((str(image_path), str(exc)))

    if not results:
        raise RuntimeError("All files failed to process; no report generated.")

    df = to_dataframe(results)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="analysis")
        summary = pd.DataFrame(
            {
                "total_input_files": [len(images)],
                "processed_ok": [len(results)],
                "failed": [len(failed)],
            }
        )
        summary.to_excel(writer, index=False, sheet_name="summary")
        if failed:
            pd.DataFrame(failed, columns=["path", "error"]).to_excel(
                writer, index=False, sheet_name="failures"
            )

    print(f"Analyzed {len(results)} / {len(images)} image(s). Report saved to: {output}")
    if failed:
        print(f"Skipped {len(failed)} file(s). Check 'failures' sheet in report.")


if __name__ == "__main__":
    main()
