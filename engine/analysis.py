"""Image statistics: luma percentiles, noise sigma, saturation stats.

Input convention: BGR uint8 numpy arrays. All internal math is float32 in
[0, 1]; functions are pure and never mutate their input.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger("leica")

_PERCENTILES: tuple[int, ...] = (1, 5, 25, 50, 75, 95, 99)

# Immerkaer Laplacian mask; for i.i.d. Gaussian noise its response std is
# 6 * sigma (sqrt of the sum of squared coefficients = sqrt(36)).
_LAPLACIAN_K = np.array(
    [[1.0, -2.0, 1.0],
     [-2.0, 4.0, -2.0],
     [1.0, -2.0, 1.0]],
    dtype=np.float32,
)


@dataclass
class ImageStats:
    luma_p: dict[int, float]   # percentiles {1,5,25,50,75,95,99} of luma, float 0..1
    noise_sigma: float         # estimated noise std on [0,1] scale
    mean_sat: float            # mean HSV saturation 0..1
    is_lowkey: bool            # p50 < 0.30
    clipped_high: float        # fraction of pixels with luma > 0.98


def estimate_noise_sigma(img: np.ndarray) -> float:
    """Estimate the noise std of a BGR uint8 image on the [0, 1] scale.

    Median absolute deviation of the Laplacian response on the green channel
    (robust to image structure). Large images are stride-subsampled — NOT
    interpolation-resized, which would average away the very noise we measure.
    """
    green = img[:, :, 1].astype(np.float32) / 255.0  # green channel, [0, 1]
    h, w = green.shape
    if h < 3 or w < 3:
        return 0.0
    step = max(1, int(np.ceil(max(h, w) / 2048)))
    if step > 1:
        green = green[::step, ::step]
        if green.shape[0] < 3 or green.shape[1] < 3:
            return 0.0
    lap = cv2.filter2D(green, cv2.CV_32F, _LAPLACIAN_K)
    if lap.shape[0] > 2 and lap.shape[1] > 2:
        lap = lap[1:-1, 1:-1]  # drop border rows/cols (reflection artifacts)
    # MAD -> std of the response (/0.6745), response std -> noise sigma (/6).
    sigma = float(np.median(np.abs(lap)) / (0.6745 * 6.0))
    return sigma


def compute_stats(img: np.ndarray) -> ImageStats:
    """Compute :class:`ImageStats` for a BGR uint8 image."""
    f = img.astype(np.float32) / 255.0  # BGR float32 [0, 1]
    # Rec.601 luma from BGR channel order.
    luma = 0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2]
    values = np.percentile(luma, _PERCENTILES)
    luma_p = {int(p): float(v) for p, v in zip(_PERCENTILES, values)}
    # uint8 BGR -> HSV: S channel is 0..255, normalize to 0..1.
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mean_sat = float(hsv[:, :, 1].mean() / 255.0)
    return ImageStats(
        luma_p=luma_p,
        noise_sigma=estimate_noise_sigma(img),
        mean_sat=mean_sat,
        is_lowkey=luma_p[50] < 0.30,
        clipped_high=float((luma > 0.98).mean()),
    )
