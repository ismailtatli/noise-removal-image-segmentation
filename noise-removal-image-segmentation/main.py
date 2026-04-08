import os
from typing import Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio


# ---------------------------------------------------
# Configuration
# ---------------------------------------------------
INPUT_IMAGE_PATH = "images/image.png"
OUTPUT_IMAGE_PATH = "results/results_overview.png"
OUTPUT_METRICS_PATH = "results/metrics.txt"
RANDOM_SEED = 42


# ---------------------------------------------------
# Utility functions
# ---------------------------------------------------
def ensure_output_directory(filepath: str) -> None:
    directory = os.path.dirname(filepath)
    if directory:
        os.makedirs(directory, exist_ok=True)


def load_grayscale_image(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return image


# ---------------------------------------------------
# Noise functions
# ---------------------------------------------------
def add_gaussian_noise(img: np.ndarray, mean: float = 0, sigma: float = 25) -> np.ndarray:
    noise = np.random.normal(mean, sigma, img.shape)
    noisy = img.astype(np.float32) + noise
    noisy = np.clip(noisy, 0, 255)
    return noisy.astype(np.uint8)


def add_salt_pepper_noise(img: np.ndarray, prob: float = 0.02) -> np.ndarray:
    noisy = img.copy()
    random_matrix = np.random.rand(*img.shape)

    noisy[random_matrix < prob] = 0
    noisy[random_matrix > 1 - prob] = 255

    return noisy


# ---------------------------------------------------
# Denoising
# ---------------------------------------------------
def apply_gaussian_filter(img: np.ndarray, kernel_size: Tuple[int, int] = (5, 5)) -> np.ndarray:
    return cv2.GaussianBlur(img, kernel_size, 0)


def apply_median_filter(img: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    return cv2.medianBlur(img, kernel_size)


# ---------------------------------------------------
# Segmentation
# ---------------------------------------------------
def otsu_segmentation(img: np.ndarray) -> np.ndarray:
    _, segmented = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return segmented


def create_reference_segmentation(img: np.ndarray) -> np.ndarray:
    """
    Reference binary mask generated from original image.
    This is used for IoU comparison.
    """
    return otsu_segmentation(img)


# ---------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------
def calculate_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    mask1_bool = mask1 > 0
    mask2_bool = mask2 > 0

    intersection = np.logical_and(mask1_bool, mask2_bool).sum()
    union = np.logical_or(mask1_bool, mask2_bool).sum()

    if union == 0:
        return 0.0

    return intersection / union


def evaluate_image_quality(original: np.ndarray, filtered: np.ndarray) -> Tuple[float, float]:
    mse_value = mean_squared_error(original, filtered)
    psnr_value = peak_signal_noise_ratio(original, filtered)
    return mse_value, psnr_value


# ---------------------------------------------------
# Save metrics
# ---------------------------------------------------
def save_metrics_text(
    path: str,
    mse_gaussian: float,
    psnr_gaussian: float,
    iou_gaussian: float,
    mse_median: float,
    psnr_median: float,
    iou_median: float,
) -> None:
    ensure_output_directory(path)

    content = (
        "Noise Removal and Segmentation Metrics\n"
        "=====================================\n\n"
        "Gaussian Filter Results\n"
        f"MSE  : {mse_gaussian:.4f}\n"
        f"PSNR : {psnr_gaussian:.4f}\n"
        f"IoU  : {iou_gaussian:.4f}\n\n"
        "Median Filter Results\n"
        f"MSE  : {mse_median:.4f}\n"
        f"PSNR : {psnr_median:.4f}\n"
        f"IoU  : {iou_median:.4f}\n"
    )

    with open(path, "w", encoding="utf-8") as file:
        file.write(content)


# ---------------------------------------------------
# Visualization
# ---------------------------------------------------
def save_result_figure(images: list, titles: list, output_path: str) -> None:
    ensure_output_directory(output_path)

    plt.figure(figsize=(14, 8))

    for i in range(len(images)):
        plt.subplot(2, 4, i + 1)
        plt.imshow(images[i], cmap="gray")
        plt.title(titles[i])
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------
# Main
# ---------------------------------------------------
def main() -> None:
    np.random.seed(RANDOM_SEED)

    # 1. Load image
    image = load_grayscale_image(INPUT_IMAGE_PATH)

    # 2. Add noise
    noisy_gaussian = add_gaussian_noise(image)
    noisy_sp = add_salt_pepper_noise(image)

    # 3. Denoising
    gaussian_filtered = apply_gaussian_filter(noisy_gaussian)
    median_filtered = apply_median_filter(noisy_sp)

    # 4. Segmentation
    seg_gaussian = otsu_segmentation(gaussian_filtered)
    seg_median = otsu_segmentation(median_filtered)

    # 5. Reference mask for IoU
    reference_seg = create_reference_segmentation(image)

    # 6. Metrics
    mse_gaussian, psnr_gaussian = evaluate_image_quality(image, gaussian_filtered)
    mse_median, psnr_median = evaluate_image_quality(image, median_filtered)

    iou_gaussian = calculate_iou(reference_seg, seg_gaussian)
    iou_median = calculate_iou(reference_seg, seg_median)

    # 7. Print metrics
    print("Gaussian Filter Results")
    print(f"MSE : {mse_gaussian:.4f}")
    print(f"PSNR: {psnr_gaussian:.4f}")
    print(f"IoU : {iou_gaussian:.4f}")

    print("\nMedian Filter Results")
    print(f"MSE : {mse_median:.4f}")
    print(f"PSNR: {psnr_median:.4f}")
    print(f"IoU : {iou_median:.4f}")

    # 8. Save metrics
    save_metrics_text(
        OUTPUT_METRICS_PATH,
        mse_gaussian,
        psnr_gaussian,
        iou_gaussian,
        mse_median,
        psnr_median,
        iou_median,
    )

    # 9. Save figure
    titles = [
        "Original",
        "Gaussian Noise",
        "Gaussian Filter",
        "Otsu after Gaussian",
        "Salt & Pepper Noise",
        "Median Filter",
        "Otsu after Median",
    ]

    images = [
        image,
        noisy_gaussian,
        gaussian_filtered,
        seg_gaussian,
        noisy_sp,
        median_filtered,
        seg_median,
    ]

    save_result_figure(images, titles, OUTPUT_IMAGE_PATH)


if __name__ == "__main__":
    main()