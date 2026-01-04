#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Date    : 2024
# @Author  : Privacy Research
# @Description : LPIPS (Learned Perceptual Image Patch Similarity) loss

"""
LPIPS (Learned Perceptual Image Patch Similarity) implementation.

LPIPS measures perceptual similarity between images using deep features from
a pre-trained network (typically VGG or AlexNet). It's more aligned with
human perception than pixel-wise metrics like MSE or even SSIM.

This implementation uses VGG16 features for computing perceptual distance.

References:
- "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric" (CVPR 2018)
- https://github.com/richzhang/PerceptualSimilarity
"""

import tensorflow as tf
import numpy as np


class VGGPerceptualLoss:
    """LPIPS-style perceptual loss using VGG16 features.

    Computes perceptual similarity by comparing deep features extracted
    from multiple layers of a pre-trained VGG16 network.
    """

    # Layers to extract features from (conv outputs before max pooling)
    LAYER_NAMES = [
        'block1_conv2',
        'block2_conv2',
        'block3_conv3',
        'block4_conv3',
        'block5_conv3'
    ]

    # Weights for each layer (learned in original LPIPS, approximated here)
    LAYER_WEIGHTS = [1.0, 1.0, 1.0, 1.0, 1.0]

    def __init__(self, input_shape=(112, 112, 3)):
        """Initialize VGG perceptual loss model.

        Args:
            input_shape: Shape of input images (H, W, C)
        """
        self.input_shape = input_shape
        self.model = None
        self._build_model()

    def _build_model(self):
        """Build VGG16 feature extraction model."""
        try:
            from tensorflow.keras.applications import VGG16
            from tensorflow.keras.models import Model

            # Load VGG16 pretrained on ImageNet
            vgg = VGG16(weights='imagenet', include_top=False,
                        input_shape=self.input_shape)

            # Freeze weights
            vgg.trainable = False

            # Extract outputs from specified layers
            outputs = [vgg.get_layer(name).output for name in self.LAYER_NAMES]

            # Create multi-output model
            self.model = Model(inputs=vgg.input, outputs=outputs)

        except Exception as e:
            print(f"Warning: Could not load VGG16 for LPIPS: {e}")
            print("LPIPS loss will be disabled")
            self.model = None

    def preprocess(self, img):
        """Preprocess image for VGG16.

        Args:
            img: Image tensor (batch, h, w, 3) in [0, 255] RGB

        Returns:
            Preprocessed image for VGG16
        """
        # VGG16 expects BGR with mean subtraction
        # Mean values for ImageNet
        mean = tf.constant([103.939, 116.779, 123.68], dtype=tf.float32)

        # RGB to BGR
        img_bgr = img[..., ::-1]

        # Subtract mean
        return img_bgr - mean

    def extract_features(self, img):
        """Extract multi-scale features from image.

        Args:
            img: Image tensor (batch, h, w, 3) in [0, 255]

        Returns:
            List of feature tensors from each layer
        """
        if self.model is None:
            return None

        # Preprocess
        preprocessed = self.preprocess(img)

        # Resize to VGG input size if needed
        if img.shape[1] != self.input_shape[0] or img.shape[2] != self.input_shape[1]:
            preprocessed = tf.image.resize(preprocessed,
                                           [self.input_shape[0], self.input_shape[1]])

        # Extract features
        return self.model(preprocessed, training=False)

    def compute_loss(self, img1, img2, normalize=True):
        """Compute LPIPS-style perceptual loss between two images.

        Args:
            img1: First image tensor (batch, h, w, 3) in [0, 255]
            img2: Second image tensor (batch, h, w, 3) in [0, 255]
            normalize: Whether to L2-normalize features before comparison

        Returns:
            Scalar loss value (lower = more similar)
        """
        if self.model is None:
            # Fallback to simple MSE if VGG not available
            return tf.reduce_mean(tf.square(img1 - img2)) / (255.0 * 255.0)

        # Extract features
        features1 = self.extract_features(img1)
        features2 = self.extract_features(img2)

        total_loss = 0.0

        for feat1, feat2, weight in zip(features1, features2, self.LAYER_WEIGHTS):
            if normalize:
                # L2 normalize along channel dimension
                feat1 = tf.nn.l2_normalize(feat1, axis=-1)
                feat2 = tf.nn.l2_normalize(feat2, axis=-1)

            # Compute squared difference
            diff = tf.square(feat1 - feat2)

            # Average over spatial dimensions and channels
            layer_loss = tf.reduce_mean(diff)

            total_loss += weight * layer_loss

        return total_loss / len(self.LAYER_WEIGHTS)

    def __call__(self, img1, img2):
        """Compute perceptual loss (callable interface)."""
        return self.compute_loss(img1, img2)


class SimplifiedLPIPS:
    """Simplified LPIPS that doesn't require VGG weights.

    Uses a simple multi-scale feature comparison based on Gaussian pyramids.
    Less accurate than VGG-based LPIPS but works without pretrained weights.
    """

    def __init__(self, num_scales=4):
        """Initialize simplified LPIPS.

        Args:
            num_scales: Number of pyramid scales
        """
        self.num_scales = num_scales

    def gaussian_pyramid(self, img, num_scales):
        """Build Gaussian pyramid.

        Args:
            img: Image tensor
            num_scales: Number of scales

        Returns:
            List of images at different scales
        """
        pyramid = [img]
        current = img

        for _ in range(num_scales - 1):
            # Blur and downsample
            blurred = tf.nn.avg_pool2d(current, ksize=2, strides=2, padding='SAME')
            pyramid.append(blurred)
            current = blurred

        return pyramid

    def compute_loss(self, img1, img2):
        """Compute multi-scale perceptual loss.

        Args:
            img1, img2: Image tensors (batch, h, w, 3) in [0, 255]

        Returns:
            Scalar loss value
        """
        # Normalize to [0, 1]
        img1_norm = img1 / 255.0
        img2_norm = img2 / 255.0

        # Build pyramids
        pyr1 = self.gaussian_pyramid(img1_norm, self.num_scales)
        pyr2 = self.gaussian_pyramid(img2_norm, self.num_scales)

        total_loss = 0.0

        for scale, (p1, p2) in enumerate(zip(pyr1, pyr2)):
            # Compute gradient magnitudes
            grad1_x = p1[:, :, 1:, :] - p1[:, :, :-1, :]
            grad1_y = p1[:, 1:, :, :] - p1[:, :-1, :, :]
            grad2_x = p2[:, :, 1:, :] - p2[:, :, :-1, :]
            grad2_y = p2[:, 1:, :, :] - p2[:, :-1, :, :]

            # Gradient magnitude difference
            grad_diff_x = tf.reduce_mean(tf.abs(grad1_x - grad2_x))
            grad_diff_y = tf.reduce_mean(tf.abs(grad1_y - grad2_y))

            # Intensity difference
            intensity_diff = tf.reduce_mean(tf.abs(p1 - p2))

            # Weight lower scales less
            weight = 1.0 / (2 ** scale)
            total_loss += weight * (grad_diff_x + grad_diff_y + intensity_diff)

        return total_loss / self.num_scales

    def __call__(self, img1, img2):
        return self.compute_loss(img1, img2)


# Global instance for easy access
_vgg_lpips = None
_simple_lpips = None


def get_lpips_model(use_vgg=True):
    """Get LPIPS model instance (singleton).

    Args:
        use_vgg: Whether to use VGG-based LPIPS

    Returns:
        LPIPS model instance
    """
    global _vgg_lpips, _simple_lpips

    if use_vgg:
        if _vgg_lpips is None:
            _vgg_lpips = VGGPerceptualLoss()
        return _vgg_lpips
    else:
        if _simple_lpips is None:
            _simple_lpips = SimplifiedLPIPS()
        return _simple_lpips


def compute_lpips_loss(img1, img2, use_vgg=True):
    """Compute LPIPS loss between two images.

    Convenience function that uses a singleton LPIPS model.

    Args:
        img1, img2: Image tensors (batch, h, w, 3) in [0, 255]
        use_vgg: Whether to use VGG-based LPIPS

    Returns:
        Scalar loss value
    """
    model = get_lpips_model(use_vgg)
    return model(img1, img2)
