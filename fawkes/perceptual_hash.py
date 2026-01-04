#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Date    : 2024
# @Author  : Privacy Research
# @Description : Differentiable perceptual hash functions for adversarial optimization

"""
Differentiable implementations of dHash and pHash for use in adversarial optimization.

These implementations use soft thresholds (sigmoid) instead of hard comparisons,
making them suitable for gradient-based optimization while approximating the
behavior of standard perceptual hash algorithms.

References:
- dHash: http://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html
- pHash: https://www.phash.org/
- "It's Not What It Looks Like" (CCS '21): https://gangw.cs.illinois.edu/PHashing.pdf
"""

import tensorflow as tf
import numpy as np


def compute_dhash(img, hash_size=8, temperature=10.0):
    """
    Differentiable dHash (difference hash) implementation.

    dHash computes a perceptual hash by:
    1. Resize image to (hash_size, hash_size + 1)
    2. Convert to grayscale
    3. Compare adjacent horizontal pixels
    4. Generate hash based on whether right > left

    Args:
        img: Input image tensor of shape (batch, height, width, channels)
             Values should be in range [0, 1]
        hash_size: Size of the hash (produces hash_size * hash_size bits)
        temperature: Temperature for sigmoid (higher = sharper threshold)

    Returns:
        Tensor of shape (batch, hash_size * hash_size) with values in [0, 1]
    """
    # Ensure 4D tensor
    if len(img.shape) == 3:
        img = tf.expand_dims(img, 0)

    # Resize to (hash_size, hash_size + 1)
    resized = tf.image.resize(img, [hash_size, hash_size + 1],
                               method=tf.image.ResizeMethod.BILINEAR)

    # Convert to grayscale (average across channels)
    gray = tf.reduce_mean(resized, axis=-1)  # (batch, hash_size, hash_size + 1)

    # Compute horizontal differences (right - left)
    diff = gray[:, :, 1:] - gray[:, :, :-1]  # (batch, hash_size, hash_size)

    # Soft threshold using sigmoid (differentiable approximation of >0)
    # Higher temperature makes it closer to hard threshold
    hash_bits = tf.sigmoid(diff * temperature)

    # Flatten to 1D hash
    return tf.reshape(hash_bits, [tf.shape(img)[0], hash_size * hash_size])


def compute_dhash_vertical(img, hash_size=8, temperature=10.0):
    """
    Differentiable vertical dHash variant.

    Same as dHash but compares vertical adjacent pixels instead of horizontal.
    Can be combined with horizontal dHash for more robust matching.

    Args:
        img: Input image tensor of shape (batch, height, width, channels)
        hash_size: Size of the hash
        temperature: Temperature for sigmoid

    Returns:
        Tensor of shape (batch, hash_size * hash_size) with values in [0, 1]
    """
    if len(img.shape) == 3:
        img = tf.expand_dims(img, 0)

    resized = tf.image.resize(img, [hash_size + 1, hash_size],
                               method=tf.image.ResizeMethod.BILINEAR)
    gray = tf.reduce_mean(resized, axis=-1)

    # Vertical differences (bottom - top)
    diff = gray[:, 1:, :] - gray[:, :-1, :]

    hash_bits = tf.sigmoid(diff * temperature)
    return tf.reshape(hash_bits, [tf.shape(img)[0], hash_size * hash_size])


def compute_phash(img, hash_size=8, highfreq_factor=4, temperature=10.0):
    """
    Differentiable pHash (perceptual hash) implementation using DCT.

    pHash computes a perceptual hash by:
    1. Resize image to hash_size * highfreq_factor
    2. Convert to grayscale
    3. Apply 2D DCT (Discrete Cosine Transform)
    4. Keep only top-left low frequency components
    5. Compare each DCT coefficient to median

    Args:
        img: Input image tensor of shape (batch, height, width, channels)
             Values should be in range [0, 1]
        hash_size: Size of the final hash (hash_size x hash_size bits)
        highfreq_factor: Factor to multiply hash_size for initial resize
        temperature: Temperature for sigmoid

    Returns:
        Tensor of shape (batch, hash_size * hash_size) with values in [0, 1]
    """
    if len(img.shape) == 3:
        img = tf.expand_dims(img, 0)

    size = hash_size * highfreq_factor

    # Resize to larger size for DCT
    resized = tf.image.resize(img, [size, size],
                               method=tf.image.ResizeMethod.BILINEAR)

    # Convert to grayscale
    gray = tf.reduce_mean(resized, axis=-1)  # (batch, size, size)

    # Apply 2D DCT
    # First apply DCT along rows
    dct_rows = tf.signal.dct(gray, type=2, norm='ortho')
    # Then apply DCT along columns (transpose, DCT, transpose back)
    dct_2d = tf.signal.dct(tf.transpose(dct_rows, [0, 2, 1]), type=2, norm='ortho')
    dct_2d = tf.transpose(dct_2d, [0, 2, 1])

    # Keep only top-left low frequency components (excluding DC component at [0,0])
    dct_low = dct_2d[:, :hash_size, :hash_size]

    # Flatten
    dct_flat = tf.reshape(dct_low, [tf.shape(img)[0], hash_size * hash_size])

    # Compare to median (differentiable approximation using mean as proxy)
    # True pHash uses median, but mean is differentiable and close enough
    median_approx = tf.reduce_mean(dct_flat, axis=1, keepdims=True)

    # Soft threshold
    hash_bits = tf.sigmoid((dct_flat - median_approx) * temperature)

    return hash_bits


def compute_ahash(img, hash_size=8, temperature=10.0):
    """
    Differentiable aHash (average hash) implementation.

    aHash is the simplest perceptual hash:
    1. Resize image to hash_size x hash_size
    2. Convert to grayscale
    3. Compare each pixel to mean

    Args:
        img: Input image tensor
        hash_size: Size of the hash
        temperature: Temperature for sigmoid

    Returns:
        Tensor of shape (batch, hash_size * hash_size) with values in [0, 1]
    """
    if len(img.shape) == 3:
        img = tf.expand_dims(img, 0)

    resized = tf.image.resize(img, [hash_size, hash_size],
                               method=tf.image.ResizeMethod.BILINEAR)
    gray = tf.reduce_mean(resized, axis=-1)

    # Flatten
    flat = tf.reshape(gray, [tf.shape(img)[0], hash_size * hash_size])

    # Compare to mean
    mean = tf.reduce_mean(flat, axis=1, keepdims=True)
    hash_bits = tf.sigmoid((flat - mean) * temperature)

    return hash_bits


def hash_distance(hash1, hash2):
    """
    Compute differentiable Hamming distance between two hash tensors.

    For continuous hash values in [0, 1], this approximates Hamming distance
    using L1 norm. When hash values are exactly 0 or 1, this equals Hamming.

    Args:
        hash1: First hash tensor of shape (batch, hash_bits)
        hash2: Second hash tensor of shape (batch, hash_bits)

    Returns:
        Tensor of shape (batch,) containing distances
    """
    return tf.reduce_sum(tf.abs(hash1 - hash2), axis=1)


def hash_distance_squared(hash1, hash2):
    """
    Compute squared distance between hashes (smoother gradients).

    Args:
        hash1: First hash tensor
        hash2: Second hash tensor

    Returns:
        Tensor of shape (batch,) containing squared distances
    """
    return tf.reduce_sum(tf.square(hash1 - hash2), axis=1)


def combined_hash_distance(img1, img2, hash_size=8, weights=None):
    """
    Compute combined distance using multiple hash algorithms.

    Uses dHash (horizontal), dHash (vertical), pHash, and aHash for more
    robust distance measurement.

    Args:
        img1: First image tensor (batch, h, w, c) in [0, 1]
        img2: Second image tensor (batch, h, w, c) in [0, 1]
        hash_size: Size for hash computation
        weights: Optional dict with weights for each hash type

    Returns:
        Tensor of shape (batch,) with combined distances
    """
    if weights is None:
        weights = {
            'dhash': 1.0,
            'dhash_v': 0.5,
            'phash': 1.0,
            'ahash': 0.5
        }

    total_dist = 0.0

    if weights.get('dhash', 0) > 0:
        h1 = compute_dhash(img1, hash_size)
        h2 = compute_dhash(img2, hash_size)
        total_dist += weights['dhash'] * hash_distance(h1, h2)

    if weights.get('dhash_v', 0) > 0:
        h1 = compute_dhash_vertical(img1, hash_size)
        h2 = compute_dhash_vertical(img2, hash_size)
        total_dist += weights['dhash_v'] * hash_distance(h1, h2)

    if weights.get('phash', 0) > 0:
        h1 = compute_phash(img1, hash_size)
        h2 = compute_phash(img2, hash_size)
        total_dist += weights['phash'] * hash_distance(h1, h2)

    if weights.get('ahash', 0) > 0:
        h1 = compute_ahash(img1, hash_size)
        h2 = compute_ahash(img2, hash_size)
        total_dist += weights['ahash'] * hash_distance(h1, h2)

    return total_dist


def hash_to_hex(hash_tensor, threshold=0.5):
    """
    Convert a continuous hash tensor to hexadecimal string representation.

    Useful for debugging and verification against standard implementations.

    Args:
        hash_tensor: Tensor of shape (hash_bits,) with values in [0, 1]
        threshold: Threshold for converting to binary

    Returns:
        Hexadecimal string representation of the hash
    """
    # Convert to numpy if tensor
    if hasattr(hash_tensor, 'numpy'):
        hash_tensor = hash_tensor.numpy()

    # Threshold to binary
    binary = (hash_tensor > threshold).astype(np.uint8)

    # Convert to hex
    hash_int = int(''.join(map(str, binary)), 2)
    return format(hash_int, f'0{len(binary)//4}x')


def compute_pdq_hash(img, hash_size=16, dct_size=64):
    """
    Differentiable PDQ (Perceptual DCT Quality) hash - Facebook/Meta's algorithm.

    PDQ is a 256-bit hash (16x16) that uses:
    1. Resize to 64x64
    2. Luma extraction
    3. DCT on entire image
    4. Threshold against median

    This is a differentiable approximation.

    Args:
        img: Input image tensor (batch, h, w, c) in [0, 1]
        hash_size: Size of output hash (16 for PDQ's 256 bits)
        dct_size: Size for DCT computation (64 for PDQ)

    Returns:
        Tensor of shape (batch, hash_size * hash_size) with values in [0, 1]
    """
    if len(img.shape) == 3:
        img = tf.expand_dims(img, 0)

    # Resize to DCT size (64x64 for PDQ)
    resized = tf.image.resize(img, [dct_size, dct_size],
                               method=tf.image.ResizeMethod.BILINEAR)

    # Convert to luma (Y channel)
    # Using BT.601 coefficients: Y = 0.299*R + 0.587*G + 0.114*B
    luma = 0.299 * resized[..., 0] + 0.587 * resized[..., 1] + 0.114 * resized[..., 2]

    # Apply 2D DCT
    dct_rows = tf.signal.dct(luma, type=2, norm='ortho')
    dct_2d = tf.signal.dct(tf.transpose(dct_rows, [0, 2, 1]), type=2, norm='ortho')
    dct_2d = tf.transpose(dct_2d, [0, 2, 1])

    # Keep top-left 16x16 (low frequency components)
    dct_low = dct_2d[:, :hash_size, :hash_size]

    # Flatten
    dct_flat = tf.reshape(dct_low, [tf.shape(img)[0], hash_size * hash_size])

    # PDQ uses median comparison
    # Approximation: compare to mean (differentiable)
    median_approx = tf.reduce_mean(dct_flat, axis=1, keepdims=True)

    # Soft threshold with high temperature for sharper hash
    hash_bits = tf.sigmoid((dct_flat - median_approx) * 15.0)

    return hash_bits


def compute_pdq_distance(hash1, hash2):
    """Compute PDQ-style Hamming distance.

    PDQ considers images similar if Hamming distance < 31 (out of 256 bits).

    Args:
        hash1, hash2: PDQ hash tensors

    Returns:
        Distance tensor
    """
    return tf.reduce_sum(tf.abs(hash1 - hash2), axis=1)


# Convenience functions for loss computation
def compute_hash_loss(source_img, modified_img, min_distance=10.0,
                      hash_size=8, use_phash=True, use_dhash=True, use_pdq=False):
    """
    Compute hash manipulation loss for adversarial optimization.

    The loss encourages the modified image to have a perceptual hash that
    differs from the source by at least min_distance bits.

    Args:
        source_img: Original image tensor (batch, h, w, c) in [0, 255]
        modified_img: Modified image tensor (batch, h, w, c) in [0, 255]
        min_distance: Target minimum Hamming distance
        hash_size: Size for hash computation
        use_phash: Whether to include pHash
        use_dhash: Whether to include dHash
        use_pdq: Whether to include PDQ hash (Facebook/Meta's 256-bit hash)

    Returns:
        loss: Scalar loss value (lower is better, 0 when target met)
        distance: Average achieved hash distance
    """
    # Normalize to [0, 1]
    src_norm = source_img / 255.0
    mod_norm = modified_img / 255.0

    total_dist = 0.0
    num_hashes = 0

    if use_dhash:
        src_dhash = compute_dhash(src_norm, hash_size)
        mod_dhash = compute_dhash(mod_norm, hash_size)
        total_dist += hash_distance(src_dhash, mod_dhash)
        num_hashes += 1

    if use_phash:
        src_phash = compute_phash(src_norm, hash_size)
        mod_phash = compute_phash(mod_norm, hash_size)
        total_dist += hash_distance(src_phash, mod_phash)
        num_hashes += 1

    if use_pdq:
        # PDQ uses 16x16 = 256 bits, scale distance accordingly
        src_pdq = compute_pdq_hash(src_norm)
        mod_pdq = compute_pdq_hash(mod_norm)
        # PDQ distance scaled to be comparable with 64-bit hashes
        pdq_dist = compute_pdq_distance(src_pdq, mod_pdq) / 4.0
        total_dist += pdq_dist
        num_hashes += 1

    avg_dist = total_dist / max(num_hashes, 1)

    # Loss is 0 when distance >= min_distance, positive otherwise
    loss = tf.maximum(min_distance - avg_dist, 0.0)

    return tf.reduce_mean(loss), tf.reduce_mean(avg_dist)
