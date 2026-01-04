#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Date    : 2024
# @Author  : Privacy Research
# @Description : Differentiable JPEG approximation for adversarial robustness

"""
Differentiable JPEG compression approximation for use in adversarial optimization.

JPEG compression typically destroys adversarial perturbations because:
1. It applies DCT (Discrete Cosine Transform) in 8x8 blocks
2. Quantizes DCT coefficients (lossy step)
3. The quantization step is non-differentiable

This module provides differentiable approximations that allow gradients to flow
through a simulated JPEG compression, enabling optimization of perturbations
that survive real JPEG compression.

References:
- "JPEG-resistant Adversarial Images" (NIPS 2017 Workshop)
- "Towards Deep Learning Models Resistant to Adversarial Attacks" (ICLR 2018)
"""

import tensorflow as tf
import numpy as np

# Standard JPEG luminance quantization table (quality 50)
JPEG_QUANT_TABLE_Y = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]
], dtype=np.float32)

# Chrominance quantization table
JPEG_QUANT_TABLE_C = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99]
], dtype=np.float32)


def get_quant_table(quality=75):
    """
    Get JPEG quantization table for a given quality level.

    Args:
        quality: JPEG quality (1-100, higher = better quality, less compression)

    Returns:
        Quantization table as numpy array of shape (8, 8)
    """
    if quality < 50:
        scale = 5000 / quality
    else:
        scale = 200 - quality * 2

    quant_table = np.floor((JPEG_QUANT_TABLE_Y * scale + 50) / 100)
    quant_table = np.clip(quant_table, 1, 255)
    return quant_table.astype(np.float32)


def rgb_to_ycbcr(img):
    """
    Convert RGB image to YCbCr color space.

    Args:
        img: RGB image tensor of shape (batch, height, width, 3) in [0, 255]

    Returns:
        YCbCr image tensor of same shape
    """
    # Conversion matrix
    # Y  =  0.299 R + 0.587 G + 0.114 B
    # Cb = -0.169 R - 0.331 G + 0.500 B + 128
    # Cr =  0.500 R - 0.419 G - 0.081 B + 128

    r = img[..., 0:1]
    g = img[..., 1:2]
    b = img[..., 2:3]

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0

    return tf.concat([y, cb, cr], axis=-1)


def ycbcr_to_rgb(img):
    """
    Convert YCbCr image to RGB color space.

    Args:
        img: YCbCr image tensor of shape (batch, height, width, 3)

    Returns:
        RGB image tensor of same shape in [0, 255]
    """
    y = img[..., 0:1]
    cb = img[..., 1:2] - 128.0
    cr = img[..., 2:3] - 128.0

    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb

    return tf.clip_by_value(tf.concat([r, g, b], axis=-1), 0, 255)


def dct_2d_8x8(block):
    """
    Apply 2D DCT to 8x8 blocks.

    Args:
        block: Tensor of shape (batch, 8, 8) or (batch, num_blocks, 8, 8)

    Returns:
        DCT coefficients of same shape
    """
    # Apply 1D DCT along rows then columns
    dct_rows = tf.signal.dct(block, type=2, norm='ortho')
    dct_2d = tf.signal.dct(tf.transpose(dct_rows, [0, 2, 1]), type=2, norm='ortho')
    return tf.transpose(dct_2d, [0, 2, 1])


def idct_2d_8x8(block):
    """
    Apply 2D inverse DCT to 8x8 blocks.

    Args:
        block: DCT coefficients of shape (batch, 8, 8)

    Returns:
        Spatial domain values of same shape
    """
    idct_rows = tf.signal.idct(block, type=2, norm='ortho')
    idct_2d = tf.signal.idct(tf.transpose(idct_rows, [0, 2, 1]), type=2, norm='ortho')
    return tf.transpose(idct_2d, [0, 2, 1])


def soft_round(x, temperature=0.01):
    """
    Differentiable approximation of rounding.

    Uses a smooth approximation that allows gradients to flow.
    As temperature -> 0, this approaches hard rounding.

    Args:
        x: Input tensor
        temperature: Smoothness parameter (smaller = closer to hard round)

    Returns:
        Approximately rounded values
    """
    # Straight-through estimator: use hard round in forward, soft in backward
    rounded = tf.round(x)
    # Use identity + stop_gradient trick for straight-through
    return x + tf.stop_gradient(rounded - x)


def diff_quantize(dct_coefs, quant_table, temperature=0.01):
    """
    Differentiable quantization of DCT coefficients.

    Args:
        dct_coefs: DCT coefficients tensor
        quant_table: Quantization table (8, 8)
        temperature: Smoothness for soft rounding

    Returns:
        Quantized coefficients
    """
    # Divide by quantization table
    normalized = dct_coefs / quant_table

    # Apply soft rounding
    quantized = soft_round(normalized, temperature)

    # Multiply back
    return quantized * quant_table


def image_to_blocks(img, block_size=8):
    """
    Split image into non-overlapping blocks.

    Args:
        img: Image tensor of shape (batch, height, width, channels)
        block_size: Size of blocks (default 8 for JPEG)

    Returns:
        Blocks tensor of shape (batch, num_blocks_h, num_blocks_w, block_size, block_size, channels)
    """
    batch, height, width, channels = tf.unstack(tf.shape(img))

    # Pad to multiple of block_size
    pad_h = (block_size - height % block_size) % block_size
    pad_w = (block_size - width % block_size) % block_size

    if pad_h > 0 or pad_w > 0:
        img = tf.pad(img, [[0, 0], [0, pad_h], [0, pad_w], [0, 0]], mode='REFLECT')

    # Get new dimensions
    _, new_h, new_w, _ = img.shape if img.shape[1] is not None else tf.unstack(tf.shape(img))

    # Reshape to blocks
    blocks = tf.reshape(img, [batch, new_h // block_size, block_size,
                              new_w // block_size, block_size, channels])
    blocks = tf.transpose(blocks, [0, 1, 3, 2, 4, 5])  # (batch, bh, bw, 8, 8, c)

    return blocks, (height, width)


def blocks_to_image(blocks, original_shape):
    """
    Reconstruct image from blocks.

    Args:
        blocks: Blocks tensor of shape (batch, bh, bw, 8, 8, channels)
        original_shape: Tuple of (height, width) of original image

    Returns:
        Image tensor of shape (batch, height, width, channels)
    """
    batch = tf.shape(blocks)[0]
    bh, bw = blocks.shape[1], blocks.shape[2]
    block_size = blocks.shape[3]
    channels = blocks.shape[5]

    # Transpose and reshape
    blocks = tf.transpose(blocks, [0, 1, 3, 2, 4, 5])  # (batch, bh, 8, bw, 8, c)
    img = tf.reshape(blocks, [batch, bh * block_size, bw * block_size, channels])

    # Crop to original size
    orig_h, orig_w = original_shape
    img = img[:, :orig_h, :orig_w, :]

    return img


def diff_jpeg_compress(img, quality=75, temperature=0.01):
    """
    Differentiable JPEG compression approximation.

    This function simulates JPEG compression in a way that allows gradients
    to flow through, enabling optimization of adversarial perturbations that
    survive real JPEG compression.

    Args:
        img: Input image tensor of shape (batch, height, width, 3) in [0, 255]
        quality: JPEG quality level (1-100)
        temperature: Smoothness for differentiable rounding

    Returns:
        Compressed image tensor of same shape
    """
    # Get quantization table for this quality
    quant_table = tf.constant(get_quant_table(quality), dtype=tf.float32)

    # Convert to YCbCr
    ycbcr = rgb_to_ycbcr(img)

    # Process each channel
    compressed_channels = []

    for c in range(3):
        channel = ycbcr[..., c:c + 1]

        # Level shift (center around 0)
        channel = channel - 128.0

        # Split into 8x8 blocks
        blocks, orig_shape = image_to_blocks(channel, block_size=8)
        batch = tf.shape(blocks)[0]
        bh, bw = blocks.shape[1], blocks.shape[2]

        # Reshape for DCT: (batch * bh * bw, 8, 8)
        blocks_flat = tf.reshape(blocks, [-1, 8, 8])

        # Apply DCT
        dct_coefs = dct_2d_8x8(blocks_flat)

        # Quantize (differentiable)
        # Use different table for chrominance (simplified: same table scaled)
        q_table = quant_table if c == 0 else quant_table * 1.5
        quantized = diff_quantize(dct_coefs, q_table, temperature)

        # Apply inverse DCT
        idct_blocks = idct_2d_8x8(quantized)

        # Reshape back to blocks
        blocks_reconstructed = tf.reshape(idct_blocks, [batch, bh, bw, 8, 8, 1])

        # Reconstruct image from blocks
        channel_reconstructed = blocks_to_image(blocks_reconstructed, orig_shape)

        # Reverse level shift
        channel_reconstructed = channel_reconstructed + 128.0

        compressed_channels.append(channel_reconstructed)

    # Combine channels
    compressed_ycbcr = tf.concat(compressed_channels, axis=-1)

    # Convert back to RGB
    compressed_rgb = ycbcr_to_rgb(compressed_ycbcr)

    return compressed_rgb


def diff_jpeg_compress_simple(img, quality=75):
    """
    Simplified differentiable JPEG that operates directly in RGB space.

    This is faster but less accurate than the full YCbCr version.
    Good enough for training robustness.

    Args:
        img: Input image tensor (batch, height, width, 3) in [0, 255]
        quality: JPEG quality level

    Returns:
        Compressed image tensor
    """
    quant_table = tf.constant(get_quant_table(quality), dtype=tf.float32)

    compressed_channels = []

    for c in range(3):
        channel = img[..., c:c + 1] - 128.0

        # Get blocks
        blocks, orig_shape = image_to_blocks(channel, block_size=8)
        batch = tf.shape(blocks)[0]
        bh, bw = blocks.shape[1], blocks.shape[2]

        # Flatten blocks for DCT
        blocks_flat = tf.reshape(blocks, [-1, 8, 8])

        # DCT -> Quantize -> IDCT
        dct = dct_2d_8x8(blocks_flat)
        quantized = diff_quantize(dct, quant_table)
        reconstructed = idct_2d_8x8(quantized)

        # Reshape and reconstruct
        blocks_out = tf.reshape(reconstructed, [batch, bh, bw, 8, 8, 1])
        channel_out = blocks_to_image(blocks_out, orig_shape) + 128.0

        compressed_channels.append(channel_out)

    return tf.clip_by_value(tf.concat(compressed_channels, axis=-1), 0, 255)


def random_jpeg_quality(img, quality_range=(70, 95)):
    """
    Apply JPEG compression with random quality for data augmentation.

    Args:
        img: Input image tensor
        quality_range: Tuple of (min_quality, max_quality)

    Returns:
        Compressed image with random quality
    """
    quality = tf.random.uniform([], quality_range[0], quality_range[1], dtype=tf.int32)
    quality = tf.cast(quality, tf.float32)

    # Use simple version for speed in training
    return diff_jpeg_compress_simple(img, quality)


# =============================================================================
# DCT-Domain Perturbation Functions
# =============================================================================

def compute_dct_perturbation_mask(quality=75):
    """
    Compute a mask indicating which DCT coefficients survive JPEG compression.

    Low-frequency coefficients (top-left of 8x8 block) are preserved more than
    high-frequency coefficients. This mask helps focus perturbations on
    coefficients that survive compression.

    Args:
        quality: JPEG quality level

    Returns:
        Mask tensor of shape (8, 8) with values in [0, 1]
    """
    quant_table = get_quant_table(quality)

    # Coefficients with smaller quantization values are preserved better
    # Normalize and invert: high quantization = low preservation
    max_quant = np.max(quant_table)
    preservation_mask = 1.0 - (quant_table / max_quant)

    # Further emphasize low-frequency components
    # Create distance from DC coefficient (top-left)
    y, x = np.mgrid[0:8, 0:8]
    distance = np.sqrt(x ** 2 + y ** 2) / np.sqrt(98)  # Normalize by max distance

    # Combine: low frequency + low quantization = high preservation
    combined_mask = preservation_mask * (1.0 - distance * 0.5)

    return tf.constant(combined_mask, dtype=tf.float32)


def apply_dct_perturbation(img, perturbation, quality=75):
    """
    Apply perturbation in DCT domain for better JPEG survival.

    Instead of adding perturbation in pixel space, this adds it in the
    frequency domain, focusing on low-frequency coefficients that survive
    JPEG compression.

    Args:
        img: Input image tensor (batch, h, w, 3) in [0, 255]
        perturbation: Perturbation tensor of same shape
        quality: JPEG quality to optimize for

    Returns:
        Perturbed image that survives JPEG compression better
    """
    survival_mask = compute_dct_perturbation_mask(quality)

    perturbed_channels = []

    for c in range(3):
        # Get original channel
        channel = img[..., c:c + 1] - 128.0
        pert_channel = perturbation[..., c:c + 1]

        # Convert both to blocks
        blocks, orig_shape = image_to_blocks(channel, block_size=8)
        pert_blocks, _ = image_to_blocks(pert_channel, block_size=8)

        batch = tf.shape(blocks)[0]
        bh, bw = blocks.shape[1], blocks.shape[2]

        # Flatten for DCT
        blocks_flat = tf.reshape(blocks, [-1, 8, 8])
        pert_flat = tf.reshape(pert_blocks, [-1, 8, 8])

        # Transform to DCT domain
        dct_original = dct_2d_8x8(blocks_flat)
        dct_pert = dct_2d_8x8(pert_flat)

        # Apply perturbation only to surviving coefficients
        dct_pert_masked = dct_pert * survival_mask

        # Add perturbation in DCT domain
        dct_combined = dct_original + dct_pert_masked

        # Transform back to spatial domain
        spatial = idct_2d_8x8(dct_combined)

        # Reconstruct image
        blocks_out = tf.reshape(spatial, [batch, bh, bw, 8, 8, 1])
        channel_out = blocks_to_image(blocks_out, orig_shape) + 128.0

        perturbed_channels.append(channel_out)

    return tf.clip_by_value(tf.concat(perturbed_channels, axis=-1), 0, 255)


def compute_jpeg_survival_loss(original_img, perturbed_img, quality=75):
    """
    Compute loss that encourages perturbations to survive JPEG compression.

    This loss measures how much of the perturbation is destroyed by JPEG.
    Minimizing this loss helps create more robust perturbations.

    Args:
        original_img: Original image (batch, h, w, 3) in [0, 255]
        perturbed_img: Perturbed image (batch, h, w, 3) in [0, 255]
        quality: JPEG quality level

    Returns:
        Scalar loss value (lower = better survival)
    """
    # Compute perturbation
    perturbation = perturbed_img - original_img

    # Compress the perturbed image
    compressed = diff_jpeg_compress_simple(perturbed_img, quality)

    # Compute perturbation after compression
    perturbation_after = compressed - original_img

    # Loss: how much perturbation was lost
    # We want perturbation_after to be close to perturbation
    survival_loss = tf.reduce_mean(tf.square(perturbation - perturbation_after))

    return survival_loss


def optimize_dct_perturbation(img, target_perturbation, quality=75, iterations=10):
    """
    Optimize perturbation to maximize survival through JPEG compression.

    Takes a target perturbation and finds a similar perturbation that survives
    JPEG compression better.

    Args:
        img: Original image (batch, h, w, 3) in [0, 255]
        target_perturbation: Desired perturbation
        quality: JPEG quality to survive
        iterations: Optimization iterations

    Returns:
        Optimized perturbation
    """
    survival_mask = compute_dct_perturbation_mask(quality)

    optimized_channels = []

    for c in range(3):
        channel = img[..., c:c + 1] - 128.0
        target_pert = target_perturbation[..., c:c + 1]

        # Convert to blocks
        blocks, orig_shape = image_to_blocks(channel, block_size=8)
        pert_blocks, _ = image_to_blocks(target_pert, block_size=8)

        batch = tf.shape(blocks)[0]
        bh, bw = blocks.shape[1], blocks.shape[2]

        # Flatten
        pert_flat = tf.reshape(pert_blocks, [-1, 8, 8])

        # Transform target perturbation to DCT domain
        dct_pert = dct_2d_8x8(pert_flat)

        # Mask out components that won't survive
        dct_pert_optimized = dct_pert * survival_mask

        # Amplify to compensate for quantization loss
        amplification = 1.0 / (survival_mask + 0.1)  # Avoid division by zero
        amplification = tf.minimum(amplification, 2.0)  # Cap amplification
        dct_pert_optimized = dct_pert_optimized * amplification

        # Transform back to spatial domain
        spatial_pert = idct_2d_8x8(dct_pert_optimized)

        # Reconstruct
        pert_out = tf.reshape(spatial_pert, [batch, bh, bw, 8, 8, 1])
        channel_pert = blocks_to_image(pert_out, orig_shape)

        optimized_channels.append(channel_pert)

    optimized_perturbation = tf.concat(optimized_channels, axis=-1)

    # Clip to reasonable range
    return tf.clip_by_value(optimized_perturbation, -15.0, 15.0)


class DCTRobustPerturbation:
    """
    Class for generating JPEG-robust perturbations using DCT-domain optimization.

    This class provides methods to create adversarial perturbations that are
    specifically designed to survive JPEG compression.
    """

    def __init__(self, quality=75, strength=1.0):
        """
        Initialize DCT-robust perturbation generator.

        Args:
            quality: Target JPEG quality to survive
            strength: Perturbation strength multiplier
        """
        self.quality = quality
        self.strength = strength
        self.survival_mask = compute_dct_perturbation_mask(quality)

    def project_to_jpeg_robust_space(self, perturbation):
        """
        Project a perturbation to the space of JPEG-robust perturbations.

        Removes high-frequency components that would be destroyed by JPEG.

        Args:
            perturbation: Input perturbation (batch, h, w, 3)

        Returns:
            Projected perturbation
        """
        projected_channels = []

        for c in range(3):
            pert_channel = perturbation[..., c:c + 1]

            # Convert to blocks
            blocks, orig_shape = image_to_blocks(pert_channel, block_size=8)
            batch = tf.shape(blocks)[0]
            bh, bw = blocks.shape[1], blocks.shape[2]

            # Flatten and transform
            blocks_flat = tf.reshape(blocks, [-1, 8, 8])
            dct = dct_2d_8x8(blocks_flat)

            # Project: zero out non-surviving components
            dct_projected = dct * self.survival_mask

            # Transform back
            spatial = idct_2d_8x8(dct_projected)

            # Reconstruct
            blocks_out = tf.reshape(spatial, [batch, bh, bw, 8, 8, 1])
            channel_out = blocks_to_image(blocks_out, orig_shape)

            projected_channels.append(channel_out)

        return tf.concat(projected_channels, axis=-1) * self.strength

    def compute_robustness_loss(self, original, perturbed):
        """
        Compute loss that encourages JPEG robustness.

        Args:
            original: Original image
            perturbed: Perturbed image

        Returns:
            Robustness loss
        """
        return compute_jpeg_survival_loss(original, perturbed, self.quality)
