# Noise Removal and Segmentation of Noisy Images

This project investigates how denoising methods affect image segmentation performance under noisy conditions. The study compares Gaussian filtering and Median filtering as preprocessing steps before segmentation and evaluates their effectiveness using both visual and quantitative analysis.

## Project Objective

In real-world image processing applications, noise degrades image quality and makes segmentation less reliable. The aim of this project is to analyze how different denoising techniques improve segmentation results and to determine which method performs better under noisy conditions.

## Methods Used

The project follows this pipeline:

1. Load the original grayscale image
2. Add artificial noise
   - Gaussian noise
   - Salt & Pepper noise
3. Apply denoising methods
   - Gaussian Filter
   - Median Filter
4. Perform segmentation using Otsu Thresholding
5. Evaluate the results using:
   - MSE (Mean Squared Error)
   - PSNR (Peak Signal-to-Noise Ratio)
   - IoU (Intersection over Union)

## Technologies

- Python
- OpenCV
- NumPy
- Matplotlib
- scikit-image

## Project Structure

```text
noise-removal-segmentation/
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
├── images/
│   └── image.png
├── results/
│   ├── results_overview.png
│   └── metrics.txt
├── report/
│   └── 220303044_IsmailTatli_report.pdf
└── presentation/
    └── slide2.pdf