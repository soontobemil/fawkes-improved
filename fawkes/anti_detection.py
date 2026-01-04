#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Date    : 2024
# @Author  : Privacy Research
# @Description : Anti-AI detection module to evade Reality Defender and similar systems

"""
Anti-AI Detection Module

This module adds subtle artifacts that make images appear more "natural" and less
likely to be flagged as AI-generated or manipulated by systems like Reality Defender.

Detection systems look for:
1. Too-perfect textures (no sensor noise)
2. Unnaturally smooth gradients
3. Missing JPEG compression artifacts
4. Unusual frequency domain patterns
5. Lack of lens distortion/chromatic aberration
6. Perfect color consistency (no white balance variations)

This module adds realistic camera artifacts to evade these detectors.
"""

import tensorflow as tf
import numpy as np


class AntiAIDetection:
    """Add realistic camera artifacts to evade AI-generated image detectors."""

    def __init__(self, strength='medium'):
        """Initialize anti-detection module.

        Args:
            strength: 'low', 'medium', or 'high' - controls artifact intensity
        """
        self.strength = strength
        self.params = self._get_params(strength)

    def _get_params(self, strength):
        """Get parameters based on strength level."""
        params = {
            'low': {
                'noise_std': 2.0,
                'vignette_strength': 0.05,
                'chromatic_shift': 0.5,
                'grain_intensity': 0.01,
            },
            'medium': {
                'noise_std': 4.0,
                'vignette_strength': 0.1,
                'chromatic_shift': 1.0,
                'grain_intensity': 0.02,
            },
            'high': {
                'noise_std': 6.0,
                'vignette_strength': 0.15,
                'chromatic_shift': 1.5,
                'grain_intensity': 0.03,
            }
        }
        return params.get(strength, params['medium'])

    def add_sensor_noise(self, img):
        """Add realistic camera sensor noise (shot noise + read noise).

        Real cameras have:
        - Shot noise (Poisson, signal-dependent)
        - Read noise (Gaussian, signal-independent)

        Args:
            img: Image tensor (batch, h, w, c) in [0, 255]

        Returns:
            Image with realistic sensor noise
        """
        # Read noise (Gaussian)
        read_noise = tf.random.normal(
            tf.shape(img),
            mean=0.0,
            stddev=self.params['noise_std']
        )

        # Shot noise (Poisson-like, approximated with signal-dependent Gaussian)
        # Variance proportional to signal intensity
        signal_normalized = img / 255.0
        shot_noise_std = tf.sqrt(signal_normalized * 0.5) * self.params['noise_std']
        shot_noise = tf.random.normal(tf.shape(img), mean=0.0, stddev=1.0) * shot_noise_std * 255.0

        # Combine noises
        noisy_img = img + read_noise + shot_noise

        return tf.clip_by_value(noisy_img, 0.0, 255.0)

    def add_vignetting(self, img):
        """Add natural lens vignetting (darker corners).

        Args:
            img: Image tensor (batch, h, w, c) in [0, 255]

        Returns:
            Image with vignette effect
        """
        batch_size = tf.shape(img)[0]
        height = tf.shape(img)[1]
        width = tf.shape(img)[2]

        # Create coordinate grid
        y = tf.linspace(-1.0, 1.0, height)
        x = tf.linspace(-1.0, 1.0, width)
        xx, yy = tf.meshgrid(x, y)

        # Distance from center
        dist = tf.sqrt(xx ** 2 + yy ** 2)

        # Vignette mask (1 at center, darker at edges)
        strength = self.params['vignette_strength']
        vignette = 1.0 - strength * (dist ** 2)
        vignette = tf.maximum(vignette, 0.5)  # Don't go too dark

        # Expand dims for broadcasting
        vignette = tf.expand_dims(tf.expand_dims(vignette, 0), -1)

        return img * vignette

    def add_chromatic_aberration(self, img):
        """Add subtle chromatic aberration (color fringing at edges).

        Real lenses have different focal lengths for different wavelengths,
        causing color separation especially at image edges.

        Args:
            img: Image tensor (batch, h, w, c) in [0, 255]

        Returns:
            Image with chromatic aberration
        """
        shift = self.params['chromatic_shift']

        # Separate channels
        r, g, b = img[..., 0:1], img[..., 1:2], img[..., 2:3]

        # Create slight scaling transforms for R and B channels
        # Red channel slightly larger (shifted outward)
        # Blue channel slightly smaller (shifted inward)
        height = tf.cast(tf.shape(img)[1], tf.float32)
        width = tf.cast(tf.shape(img)[2], tf.float32)

        # Scale factors
        r_scale = 1.0 + (shift / 1000.0)
        b_scale = 1.0 - (shift / 1000.0)

        # Resize and crop back to original size
        new_h = tf.cast(height * r_scale, tf.int32)
        new_w = tf.cast(width * r_scale, tf.int32)
        r_scaled = tf.image.resize(r, [new_h, new_w])
        # Center crop
        offset_h = (new_h - tf.cast(height, tf.int32)) // 2
        offset_w = (new_w - tf.cast(width, tf.int32)) // 2
        r_cropped = r_scaled[:, offset_h:offset_h + tf.cast(height, tf.int32),
                             offset_w:offset_w + tf.cast(width, tf.int32), :]

        new_h_b = tf.cast(height * b_scale, tf.int32)
        new_w_b = tf.cast(width * b_scale, tf.int32)
        b_scaled = tf.image.resize(b, [new_h_b, new_w_b])
        # Pad to original size
        pad_h = (tf.cast(height, tf.int32) - new_h_b) // 2
        pad_w = (tf.cast(width, tf.int32) - new_w_b) // 2
        b_padded = tf.pad(b_scaled,
                         [[0, 0], [pad_h, tf.cast(height, tf.int32) - new_h_b - pad_h],
                          [pad_w, tf.cast(width, tf.int32) - new_w_b - pad_w], [0, 0]],
                         mode='REFLECT')

        # Ensure same shape
        r_final = tf.image.resize(r_cropped, [tf.cast(height, tf.int32), tf.cast(width, tf.int32)])
        b_final = tf.image.resize(b_padded, [tf.cast(height, tf.int32), tf.cast(width, tf.int32)])

        return tf.concat([r_final, g, b_final], axis=-1)

    def add_film_grain(self, img):
        """Add realistic film grain texture.

        Film grain has specific statistical properties that differ from
        digital noise and make images appear more "natural".

        Args:
            img: Image tensor (batch, h, w, c) in [0, 255]

        Returns:
            Image with film grain
        """
        intensity = self.params['grain_intensity']

        # Generate grain pattern
        grain = tf.random.normal(tf.shape(img), mean=0.0, stddev=1.0)

        # Make grain luminance-dependent (more visible in midtones)
        luminance = tf.reduce_mean(img, axis=-1, keepdims=True) / 255.0
        grain_strength = 4.0 * luminance * (1.0 - luminance)  # Peaks at 0.5

        grain_scaled = grain * grain_strength * intensity * 255.0

        return tf.clip_by_value(img + grain_scaled, 0.0, 255.0)

    def add_cfa_artifacts(self, img):
        """Add subtle Color Filter Array (Bayer pattern) demosaicing artifacts.

        Real digital cameras use a Bayer pattern CFA, and demosaicing
        introduces specific artifacts that AI-generated images lack.

        Args:
            img: Image tensor (batch, h, w, c) in [0, 255]

        Returns:
            Image with subtle CFA artifacts
        """
        # Create a subtle checkerboard pattern to simulate CFA interpolation
        height = tf.shape(img)[1]
        width = tf.shape(img)[2]

        # Generate 2x2 repeating pattern
        pattern = tf.constant([[1.0, 0.98], [0.98, 1.0]], dtype=tf.float32)

        # Tile to image size
        tiles_h = (height + 1) // 2
        tiles_w = (width + 1) // 2
        pattern_tiled = tf.tile(pattern, [tiles_h, tiles_w])
        pattern_tiled = pattern_tiled[:height, :width]

        # Expand for broadcasting
        pattern_tiled = tf.expand_dims(tf.expand_dims(pattern_tiled, 0), -1)

        # Apply subtle modulation
        return img * pattern_tiled

    def add_jpeg_artifacts_if_missing(self, img, quality=85):
        """Ensure image has realistic JPEG compression artifacts.

        AI detectors often check for JPEG artifacts. This adds them if
        the image appears too clean.

        Args:
            img: Image tensor (batch, h, w, c) in [0, 255]
            quality: JPEG quality level

        Returns:
            Image with JPEG artifacts
        """
        # Simple 8x8 block boundary artifacts simulation
        # Real JPEG compresses 8x8 blocks independently

        # Add very subtle block boundary discontinuities
        batch_size = tf.shape(img)[0]
        height = tf.shape(img)[1]
        width = tf.shape(img)[2]

        # Create block boundary mask
        y_coords = tf.range(height)
        x_coords = tf.range(width)
        y_boundary = tf.cast(y_coords % 8 == 0, tf.float32)
        x_boundary = tf.cast(x_coords % 8 == 0, tf.float32)

        # Combine into 2D mask
        boundary_mask = tf.maximum(
            tf.expand_dims(y_boundary, 1),
            tf.expand_dims(x_boundary, 0)
        )

        # Very subtle perturbation at block boundaries
        boundary_noise = tf.random.normal([height, width], mean=0.0, stddev=0.5)
        boundary_effect = boundary_mask * boundary_noise

        # Expand dims for broadcasting
        boundary_effect = tf.expand_dims(tf.expand_dims(boundary_effect, 0), -1)

        return img + boundary_effect

    def apply_all(self, img, skip=None):
        """Apply all anti-detection transformations.

        Args:
            img: Image tensor (batch, h, w, c) in [0, 255]
            skip: List of transform names to skip

        Returns:
            Image with all anti-detection artifacts applied
        """
        if skip is None:
            skip = []

        result = img

        if 'sensor_noise' not in skip:
            result = self.add_sensor_noise(result)

        if 'vignetting' not in skip:
            result = self.add_vignetting(result)

        if 'chromatic_aberration' not in skip:
            result = self.add_chromatic_aberration(result)

        if 'film_grain' not in skip:
            result = self.add_film_grain(result)

        if 'cfa_artifacts' not in skip:
            result = self.add_cfa_artifacts(result)

        if 'jpeg_artifacts' not in skip:
            result = self.add_jpeg_artifacts_if_missing(result)

        return tf.clip_by_value(result, 0.0, 255.0)


def add_anti_detection_artifacts(img, strength='medium'):
    """Convenience function to apply anti-AI detection artifacts.

    Args:
        img: Image tensor (batch, h, w, c) in [0, 255]
        strength: 'low', 'medium', or 'high'

    Returns:
        Image with anti-detection artifacts
    """
    detector = AntiAIDetection(strength=strength)
    return detector.apply_all(img)


class DifferentiableAntiDetection:
    """Differentiable version of anti-detection for use in optimization loop.

    This version uses soft, differentiable operations that can be included
    in the adversarial optimization process.
    """

    def __init__(self, temperature=10.0):
        """Initialize differentiable anti-detection.

        Args:
            temperature: Controls sharpness of soft operations
        """
        self.temperature = temperature

    def compute_naturalness_loss(self, img):
        """Compute loss that encourages "natural" image statistics.

        AI-generated images often have unusual statistical properties:
        - Too-smooth local gradients
        - Unusual frequency distribution
        - Missing sensor noise patterns

        This loss encourages the image to have natural statistics.

        Args:
            img: Image tensor (batch, h, w, c) in [0, 255]

        Returns:
            Scalar loss value (lower = more natural)
        """
        img_norm = img / 255.0

        # 1. Local gradient variance (real images have texture)
        grad_x = img_norm[:, :, 1:, :] - img_norm[:, :, :-1, :]
        grad_y = img_norm[:, 1:, :, :] - img_norm[:, :-1, :, :]

        # Variance of gradients (should not be too low)
        grad_var_x = tf.math.reduce_variance(grad_x)
        grad_var_y = tf.math.reduce_variance(grad_y)
        smoothness_penalty = tf.maximum(0.001 - grad_var_x, 0) + tf.maximum(0.001 - grad_var_y, 0)

        # 2. High-frequency content check
        # Use Laplacian as proxy for high-frequency content
        laplacian_kernel = tf.constant([
            [[0., 1., 0.],
             [1., -4., 1.],
             [0., 1., 0.]]
        ], dtype=tf.float32)
        laplacian_kernel = tf.expand_dims(tf.expand_dims(laplacian_kernel, -1), -1)

        # Apply to grayscale
        gray = tf.reduce_mean(img_norm, axis=-1, keepdims=True)
        laplacian = tf.nn.conv2d(gray, laplacian_kernel, strides=[1, 1, 1, 1], padding='SAME')
        hf_content = tf.reduce_mean(tf.abs(laplacian))

        # Penalize if high-frequency content is too low (too smooth)
        hf_penalty = tf.maximum(0.01 - hf_content, 0)

        # 3. Color channel correlation (real images have correlated channels)
        r, g, b = img_norm[..., 0], img_norm[..., 1], img_norm[..., 2]
        rg_corr = tf.reduce_mean(r * g) - tf.reduce_mean(r) * tf.reduce_mean(g)
        gb_corr = tf.reduce_mean(g * b) - tf.reduce_mean(g) * tf.reduce_mean(b)
        rb_corr = tf.reduce_mean(r * b) - tf.reduce_mean(r) * tf.reduce_mean(b)

        # Penalize if correlations are too weak
        corr_penalty = (tf.maximum(0.1 - tf.abs(rg_corr), 0) +
                       tf.maximum(0.1 - tf.abs(gb_corr), 0) +
                       tf.maximum(0.1 - tf.abs(rb_corr), 0))

        total_loss = smoothness_penalty * 100 + hf_penalty * 10 + corr_penalty * 10

        return total_loss

    def compute_frequency_naturalness(self, img):
        """Check frequency domain for natural statistics.

        AI-generated images often have unusual frequency distributions.

        Args:
            img: Image tensor (batch, h, w, c) in [0, 255]

        Returns:
            Loss value for frequency naturalness
        """
        img_norm = img / 255.0
        gray = tf.reduce_mean(img_norm, axis=-1)

        # Apply 2D DCT
        dct = tf.signal.dct(gray, type=2, norm='ortho')
        dct_2d = tf.signal.dct(tf.transpose(dct, [0, 2, 1]), type=2, norm='ortho')
        dct_2d = tf.transpose(dct_2d, [0, 2, 1])

        # Natural images have specific frequency falloff (roughly 1/f)
        # Compute energy in different frequency bands
        h, w = tf.shape(dct_2d)[1], tf.shape(dct_2d)[2]

        # Low, mid, high frequency regions
        low_freq = tf.reduce_mean(tf.abs(dct_2d[:, :h//4, :w//4]))
        mid_freq = tf.reduce_mean(tf.abs(dct_2d[:, h//4:h//2, w//4:w//2]))
        high_freq = tf.reduce_mean(tf.abs(dct_2d[:, h//2:, w//2:]))

        # Natural ratio: low > mid > high
        ratio_penalty = (tf.maximum(mid_freq - low_freq, 0) +
                        tf.maximum(high_freq - mid_freq, 0))

        return ratio_penalty


def compute_anti_detection_loss(img):
    """Compute total anti-AI-detection loss for optimization.

    Args:
        img: Image tensor (batch, h, w, c) in [0, 255]

    Returns:
        Scalar loss value
    """
    detector = DifferentiableAntiDetection()
    naturalness_loss = detector.compute_naturalness_loss(img)
    freq_loss = detector.compute_frequency_naturalness(img)
    return naturalness_loss + freq_loss
