#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Date    : 2024
# @Author  : Privacy Research
# @Description : Differentiable image transformations for Expectation over Transformations (EoT)

"""
Differentiable image transformations for adversarial robustness.

Expectation over Transformations (EoT) is a technique that makes adversarial
perturbations robust to image transformations by optimizing over a distribution
of transformations applied during training.

This module provides differentiable versions of common image transformations
that social media and dating platforms apply to uploaded images.

References:
- "Synthesizing Robust Adversarial Examples" (ICML 2018)
- "Expectation Over Transformation" (arXiv:1707.07397)
"""

import tensorflow as tf
import numpy as np
from fawkes.jpeg_approx import diff_jpeg_compress_simple


class DifferentiableTransforms:
    """
    Collection of differentiable image transformations for EoT.

    All transformations operate on batched images of shape (batch, height, width, channels)
    with values in [0, 255].
    """

    def __init__(self, image_size=112):
        """
        Initialize the transforms module.

        Args:
            image_size: Expected image size (default 112 for face recognition)
        """
        self.image_size = image_size

    def random_crop(self, img, crop_fraction_range=(0.85, 1.0)):
        """
        Apply random center crop to image.

        Dating platforms often crop images to focus on faces.

        Args:
            img: Image tensor (batch, h, w, c) in [0, 255]
            crop_fraction_range: Range of crop sizes as fraction of original

        Returns:
            Cropped and resized image of same shape
        """
        batch_size = tf.shape(img)[0]
        h, w = img.shape[1], img.shape[2]

        # Random crop fraction
        crop_frac = tf.random.uniform([], crop_fraction_range[0], crop_fraction_range[1])

        # Calculate crop size
        crop_h = tf.cast(tf.cast(h, tf.float32) * crop_frac, tf.int32)
        crop_w = tf.cast(tf.cast(w, tf.float32) * crop_frac, tf.int32)

        # Calculate offset for center crop with small random jitter
        offset_h = (h - crop_h) // 2
        offset_w = (w - crop_w) // 2

        # Add small random offset
        jitter_h = tf.random.uniform([], -offset_h // 2, offset_h // 2 + 1, dtype=tf.int32)
        jitter_w = tf.random.uniform([], -offset_w // 2, offset_w // 2 + 1, dtype=tf.int32)

        offset_h = tf.maximum(0, offset_h + jitter_h)
        offset_w = tf.maximum(0, offset_w + jitter_w)

        # Crop
        cropped = img[:, offset_h:offset_h + crop_h, offset_w:offset_w + crop_w, :]

        # Resize back to original size
        resized = tf.image.resize(cropped, [h, w], method='bilinear')

        return resized

    def random_resize(self, img, scale_range=(0.9, 1.1)):
        """
        Apply random resize followed by resize back to original.

        This simulates resolution changes and anti-aliasing effects.

        Args:
            img: Image tensor (batch, h, w, c)
            scale_range: Range of scale factors

        Returns:
            Transformed image of same shape
        """
        h, w = img.shape[1], img.shape[2]

        # Random scale
        scale = tf.random.uniform([], scale_range[0], scale_range[1])

        # Calculate new size
        new_h = tf.cast(tf.cast(h, tf.float32) * scale, tf.int32)
        new_w = tf.cast(tf.cast(w, tf.float32) * scale, tf.int32)

        # Resize down then up (or up then down)
        resized = tf.image.resize(img, [new_h, new_w], method='bilinear')
        restored = tf.image.resize(resized, [h, w], method='bilinear')

        return restored

    def random_rotation(self, img, max_degrees=10.0):
        """
        Apply random rotation to image.

        Args:
            img: Image tensor (batch, h, w, c)
            max_degrees: Maximum rotation in degrees

        Returns:
            Rotated image
        """
        # Random angle in radians
        angle = tf.random.uniform([], -max_degrees, max_degrees) * np.pi / 180.0

        # Use TensorFlow's rotation (works on 4D tensors)
        # Note: This rotates around center
        batch_size = tf.shape(img)[0]

        # Create rotation matrix
        cos_a = tf.cos(angle)
        sin_a = tf.sin(angle)

        # Apply rotation using tf.raw_ops.ImageProjectiveTransformV3 or similar
        # For simplicity, use tfa.image.rotate if available, otherwise approximate

        # Simple rotation using grid sampling
        h, w = img.shape[1], img.shape[2]
        h_f, w_f = tf.cast(h, tf.float32), tf.cast(w, tf.float32)

        # Create normalized coordinate grid
        x = tf.linspace(-1.0, 1.0, w)
        y = tf.linspace(-1.0, 1.0, h)
        xx, yy = tf.meshgrid(x, y)

        # Rotate coordinates
        xx_rot = xx * cos_a - yy * sin_a
        yy_rot = xx * sin_a + yy * cos_a

        # Convert back to pixel coordinates
        xx_rot = (xx_rot + 1.0) * (w_f - 1) / 2.0
        yy_rot = (yy_rot + 1.0) * (h_f - 1) / 2.0

        # Stack and reshape for gather
        grid = tf.stack([yy_rot, xx_rot], axis=-1)
        grid = tf.expand_dims(grid, 0)
        grid = tf.tile(grid, [batch_size, 1, 1, 1])

        # Use bilinear sampling (differentiable)
        rotated = self._bilinear_sample(img, grid)

        return rotated

    def _bilinear_sample(self, img, grid):
        """
        Differentiable bilinear sampling.

        Args:
            img: Image tensor (batch, h, w, c)
            grid: Sampling grid (batch, h, w, 2) containing (y, x) coordinates

        Returns:
            Sampled image
        """
        batch_size = tf.shape(img)[0]
        h, w = img.shape[1], img.shape[2]
        channels = img.shape[3]

        # Get grid coordinates
        y = grid[..., 0]
        x = grid[..., 1]

        # Clip to valid range
        x = tf.clip_by_value(x, 0, tf.cast(w - 1, tf.float32))
        y = tf.clip_by_value(y, 0, tf.cast(h - 1, tf.float32))

        # Get integer and fractional parts
        x0 = tf.cast(tf.floor(x), tf.int32)
        x1 = tf.minimum(x0 + 1, w - 1)
        y0 = tf.cast(tf.floor(y), tf.int32)
        y1 = tf.minimum(y0 + 1, h - 1)

        # Get fractional parts
        dx = x - tf.cast(x0, tf.float32)
        dy = y - tf.cast(y0, tf.float32)

        # Expand dims for broadcasting
        dx = tf.expand_dims(dx, -1)
        dy = tf.expand_dims(dy, -1)

        # Create batch indices
        batch_idx = tf.range(batch_size)
        batch_idx = tf.reshape(batch_idx, [batch_size, 1, 1])
        batch_idx = tf.tile(batch_idx, [1, h, w])

        # Gather values at four corners
        def gather_nd(y_idx, x_idx):
            indices = tf.stack([batch_idx, y_idx, x_idx], axis=-1)
            return tf.gather_nd(img, indices)

        Ia = gather_nd(y0, x0)
        Ib = gather_nd(y1, x0)
        Ic = gather_nd(y0, x1)
        Id = gather_nd(y1, x1)

        # Bilinear interpolation
        wa = (1 - dx) * (1 - dy)
        wb = (1 - dx) * dy
        wc = dx * (1 - dy)
        wd = dx * dy

        return wa * Ia + wb * Ib + wc * Ic + wd * Id

    def random_brightness(self, img, delta_range=(-0.1, 0.1)):
        """
        Apply random brightness adjustment.

        Args:
            img: Image tensor (batch, h, w, c) in [0, 255]
            delta_range: Range of brightness delta as fraction

        Returns:
            Brightness-adjusted image
        """
        delta = tf.random.uniform([], delta_range[0], delta_range[1])
        adjusted = img + delta * 255.0
        return tf.clip_by_value(adjusted, 0, 255)

    def random_contrast(self, img, contrast_range=(0.9, 1.1)):
        """
        Apply random contrast adjustment.

        Args:
            img: Image tensor in [0, 255]
            contrast_range: Range of contrast factors

        Returns:
            Contrast-adjusted image
        """
        factor = tf.random.uniform([], contrast_range[0], contrast_range[1])
        mean = tf.reduce_mean(img, axis=[1, 2, 3], keepdims=True)
        adjusted = (img - mean) * factor + mean
        return tf.clip_by_value(adjusted, 0, 255)

    def random_saturation(self, img, saturation_range=(0.9, 1.1)):
        """
        Apply random saturation adjustment.

        Args:
            img: Image tensor in [0, 255]
            saturation_range: Range of saturation factors

        Returns:
            Saturation-adjusted image
        """
        factor = tf.random.uniform([], saturation_range[0], saturation_range[1])

        # Convert to grayscale
        gray = tf.reduce_mean(img, axis=-1, keepdims=True)
        gray = tf.tile(gray, [1, 1, 1, 3])

        # Interpolate between grayscale and original
        adjusted = gray + factor * (img - gray)
        return tf.clip_by_value(adjusted, 0, 255)

    def random_jpeg(self, img, quality_range=(70, 95)):
        """
        Apply random JPEG compression.

        Args:
            img: Image tensor in [0, 255]
            quality_range: Range of JPEG quality levels

        Returns:
            JPEG-compressed image
        """
        quality = tf.random.uniform([], quality_range[0], quality_range[1])
        return diff_jpeg_compress_simple(img, quality)

    def random_noise(self, img, noise_std_range=(0.0, 5.0)):
        """
        Add random Gaussian noise.

        Args:
            img: Image tensor in [0, 255]
            noise_std_range: Range of noise standard deviation

        Returns:
            Noisy image
        """
        noise_std = tf.random.uniform([], noise_std_range[0], noise_std_range[1])
        noise = tf.random.normal(tf.shape(img), mean=0.0, stddev=noise_std)
        noisy = img + noise
        return tf.clip_by_value(noisy, 0, 255)

    def apply_transform_chain(self, img, transforms=None):
        """
        Apply a chain of transformations.

        Args:
            img: Input image tensor
            transforms: List of transform names to apply. If None, uses default chain.

        Returns:
            Transformed image
        """
        if transforms is None:
            transforms = ['crop', 'resize', 'brightness', 'contrast', 'jpeg']

        result = img

        for t in transforms:
            if t == 'crop':
                result = self.random_crop(result)
            elif t == 'resize':
                result = self.random_resize(result)
            elif t == 'rotation':
                result = self.random_rotation(result)
            elif t == 'brightness':
                result = self.random_brightness(result)
            elif t == 'contrast':
                result = self.random_contrast(result)
            elif t == 'saturation':
                result = self.random_saturation(result)
            elif t == 'jpeg':
                result = self.random_jpeg(result)
            elif t == 'noise':
                result = self.random_noise(result)

        return result

    def apply_random_transform(self, img, n_samples=4, transform_chain=None):
        """
        Apply random transformations and return multiple samples.

        This is the main function for EoT (Expectation over Transformations).

        Args:
            img: Input image tensor (batch, h, w, c)
            n_samples: Number of transformed samples to generate
            transform_chain: List of transforms to apply (default: platform-realistic chain)

        Returns:
            List of n_samples transformed images
        """
        if transform_chain is None:
            # Default chain simulating dating app processing
            transform_chain = ['crop', 'resize', 'brightness', 'contrast', 'jpeg']

        samples = []
        for _ in range(n_samples):
            transformed = self.apply_transform_chain(img, transform_chain)
            samples.append(transformed)

        return samples


def create_eot_loss_fn(base_loss_fn, transforms, n_samples=4):
    """
    Wrap a loss function with Expectation over Transformations.

    Args:
        base_loss_fn: Original loss function that takes (source, target, modified)
        transforms: DifferentiableTransforms instance
        n_samples: Number of transformed samples

    Returns:
        EoT-wrapped loss function
    """

    def eot_loss_fn(source, target, modified):
        total_loss = 0.0

        # Get transformed versions
        transformed_samples = transforms.apply_random_transform(modified, n_samples)

        for t_modified in transformed_samples:
            loss = base_loss_fn(source, target, t_modified)
            total_loss += loss

        return total_loss / n_samples

    return eot_loss_fn


# Convenience function for common platform transformations
def get_platform_transforms(platform='hinge'):
    """
    Get platform-specific transformation settings.

    Args:
        platform: Platform name ('hinge', 'tinder', 'bumble', 'general')

    Returns:
        DifferentiableTransforms instance configured for the platform
    """
    transforms = DifferentiableTransforms()

    # Platform-specific settings (these are estimates based on observed behavior)
    if platform == 'hinge':
        # Hinge applies moderate compression and some normalization
        transforms.jpeg_quality_range = (75, 90)
        transforms.crop_range = (0.9, 1.0)
    elif platform == 'tinder':
        # Tinder has similar processing
        transforms.jpeg_quality_range = (70, 85)
        transforms.crop_range = (0.85, 1.0)
    elif platform == 'bumble':
        transforms.jpeg_quality_range = (75, 90)
        transforms.crop_range = (0.9, 1.0)
    else:
        # General settings covering most cases
        transforms.jpeg_quality_range = (70, 90)
        transforms.crop_range = (0.85, 1.0)

    return transforms
