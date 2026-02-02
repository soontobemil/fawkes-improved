#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Date    : 2020-05-17
# @Author  : Shawn Shan (shansixiong@cs.uchicago.edu)
# @Link    : https://www.shawnshan.com/

import argparse
import glob
import logging
import os
import sys

logging.getLogger('tensorflow').setLevel(logging.ERROR)
os.environ["KMP_AFFINITY"] = "noverbose"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf

tf.get_logger().setLevel('ERROR')
tf.autograph.set_verbosity(3)

import numpy as np
from fawkes.differentiator import FawkesMaskGeneration
from fawkes.utils import init_gpu, dump_image, reverse_process_cloaked, \
    Faces, filter_image_paths, load_extractor

from fawkes.align_face import aligner
from fawkes.metadata import MetadataManipulator


def generate_cloak_images(protector, image_X, target_emb=None):
    cloaked_image_X = protector.compute(image_X, target_emb)
    return cloaked_image_X


IMG_SIZE = 112
PREPROCESS = 'raw'


class Fawkes(object):
    def __init__(self, feature_extractor, gpu, batch_size, mode="low"):

        self.feature_extractor = feature_extractor
        self.gpu = gpu
        self.batch_size = batch_size
        self.mode = mode
        th, max_step, lr, extractors = self.mode2param(self.mode)
        self.th = th
        self.lr = lr
        self.max_step = max_step
        if gpu is not None:
            init_gpu(gpu)

        self.aligner = aligner()

        self.protector = None
        self.protector_param = None
        self.feature_extractors_ls = [load_extractor(name) for name in extractors]

    def mode2param(self, mode):
        if mode == 'low':
            th = 0.004
            max_step = 40
            lr = 25
            extractors = ["extractor_2"]

        elif mode == 'mid':
            th = 0.012
            max_step = 75
            lr = 20
            extractors = ["extractor_0", "extractor_2"]

        elif mode == 'high':
            th = 0.017
            max_step = 150
            lr = 15
            extractors = ["extractor_0", "extractor_2"]

        elif mode == 'platform':
            # Platform-robust mode: designed to bypass Hinge/Match Group detection
            # Includes hash manipulation, JPEG robustness, and EoT
            # Optimized: 100 iterations is sufficient for hash bypass + embedding perturbation
            th = 0.015
            max_step = 100
            lr = 20
            extractors = ["extractor_0", "extractor_2"]
            # Note: hash_weight, jpeg_quality, eot_samples are set via CLI or defaults

        elif mode == 'max':
            # Maximum protection mode
            th = 0.020
            max_step = 250
            lr = 12
            extractors = ["extractor_0", "extractor_2"]

        else:
            raise Exception("mode must be one of 'low', 'mid', 'high', 'platform', 'max'")
        return th, max_step, lr, extractors

    def run_protection(self, image_paths, th=0.04, sd=1e7, lr=10, max_step=500, batch_size=1, format='png',
                       separate_target=True, debug=False, no_align=False, exp="", maximize=True,
                       save_last_on_failed=True, hash_weight=0.0, min_hash_distance=10.0,
                       jpeg_quality=0, eot_samples=0, lpips_weight=0.0,
                       anti_detection='none', anti_detection_weight=0.0,
                       randomize_metadata=False, strip_metadata=False, metadata_phone_type='random',
                       output_dir=None):

        current_param = "-".join([str(x) for x in [self.th, sd, self.lr, self.max_step, batch_size, format,
                                                   separate_target, debug, hash_weight, min_hash_distance,
                                                   jpeg_quality, eot_samples, lpips_weight,
                                                   anti_detection, anti_detection_weight]])

        image_paths, loaded_images = filter_image_paths(image_paths)

        if not image_paths:
            print("No images in the directory")
            return 3

        faces = Faces(image_paths, loaded_images, self.aligner, verbose=1, no_align=no_align)
        original_images = faces.cropped_faces

        if len(original_images) == 0:
            print("No face detected. ")
            return 2
        original_images = np.array(original_images)

        if current_param != self.protector_param:
            self.protector_param = current_param
            if self.protector is not None:
                del self.protector
            if batch_size == -1:
                batch_size = len(original_images)
            self.protector = FawkesMaskGeneration(self.feature_extractors_ls,
                                                  batch_size=batch_size,
                                                  mimic_img=True,
                                                  intensity_range=PREPROCESS,
                                                  initial_const=sd,
                                                  learning_rate=self.lr,
                                                  max_iterations=self.max_step,
                                                  l_threshold=self.th,
                                                  verbose=debug,
                                                  maximize=maximize,
                                                  keep_final=False,
                                                  image_shape=(IMG_SIZE, IMG_SIZE, 3),
                                                  loss_method='features',
                                                  tanh_process=True,
                                                  save_last_on_failed=save_last_on_failed,
                                                  hash_weight=hash_weight,
                                                  min_hash_distance=min_hash_distance,
                                                  jpeg_quality=jpeg_quality,
                                                  eot_samples=eot_samples,
                                                  lpips_weight=lpips_weight,
                                                  anti_detection=anti_detection,
                                                  anti_detection_weight=anti_detection_weight,
                                                  )
        # Process all faces at once (original working approach)
        protected_images = generate_cloak_images(self.protector, original_images)
        faces.cloaked_cropped_faces = protected_images

        final_images, images_without_face = faces.merge_faces(
            reverse_process_cloaked(protected_images, preprocess=PREPROCESS),
            reverse_process_cloaked(original_images, preprocess=PREPROCESS))

        # Initialize metadata manipulator if needed
        metadata_manipulator = None
        if randomize_metadata or strip_metadata:
            metadata_manipulator = MetadataManipulator()

        for i in range(len(final_images)):
            if i in images_without_face:
                print(f"Skipping image {i} - no face detected")
                continue
            p_img = final_images[i]

            # Apply anti-detection artifacts if enabled
            if anti_detection != 'none':
                print("Applying anti-AI detection artifacts...")
                from fawkes.anti_detection import AntiAIDetection
                detector = AntiAIDetection(strength=anti_detection)
                img_tensor = tf.expand_dims(tf.constant(p_img, dtype=tf.float32), 0)
                img_tensor = detector.apply_all(img_tensor)
                p_img = img_tensor.numpy()[0]

            path = image_paths[i]

            # Determine output path
            base_name = os.path.basename(path)
            name_without_ext = ".".join(base_name.split(".")[:-1])
            output_filename = "{}_cloaked.{}".format(name_without_ext, format)

            if output_dir:
                file_name = os.path.join(output_dir, output_filename)
            else:
                file_name = "{}_cloaked.{}".format(".".join(path.split(".")[:-1]), format)

            dump_image(p_img, file_name, format=format)
            print(f"SAVED: {file_name}")

            # Handle metadata options
            if metadata_manipulator is not None:
                try:
                    if strip_metadata:
                        metadata_manipulator.strip_exif(file_name)
                    elif randomize_metadata:
                        phone_type = metadata_phone_type if metadata_phone_type != 'random' else None
                        metadata_manipulator.randomize_metadata(file_name, phone_type=phone_type)
                except Exception as e:
                    print(f"Warning: Could not modify metadata for {file_name}: {e}")

        print("\n=== All images processed! ===")
        return 1


def main(*argv):
    if not argv:
        argv = list(sys.argv)

    try:
        import signal
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    except Exception as e:
        pass

    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', '-d', type=str,
                        help='the directory that contains images to run protection', default='imgs/')
    parser.add_argument('--output-dir', '-o', type=str,
                        help='output directory for protected images (default: same as input)', default=None)
    parser.add_argument('--gpu', '-g', type=str,
                        help='the GPU id when using GPU for optimization', default='0')
    parser.add_argument('--mode', '-m', type=str,
                        help='cloak generation mode: low, mid, high, platform, max. '
                             'platform mode enables hash bypass, JPEG robustness, and EoT for dating apps',
                        default='low')
    parser.add_argument('--feature-extractor', type=str,
                        help="name of the feature extractor used for optimization",
                        default="arcface_extractor_0")
    parser.add_argument('--th', help='only relevant with mode=custom, DSSIM threshold for perturbation', type=float,
                        default=0.01)
    parser.add_argument('--max-step', help='only relevant with mode=custom, number of steps for optimization', type=int,
                        default=1000)
    parser.add_argument('--sd', type=int, help='only relevant with mode=custom, penalty number, read more in the paper',
                        default=1e6)
    parser.add_argument('--lr', type=float, help='only relevant with mode=custom, learning rate', default=2)
    parser.add_argument('--batch-size', help="number of images to run optimization together", type=int, default=1)
    parser.add_argument('--separate_target', help="whether select separate targets for each faces in the directory",
                        action='store_true')
    parser.add_argument('--no-align', help="whether to detect and crop faces",
                        action='store_true')
    parser.add_argument('--debug', help="turn on debug and copy/paste the stdout when reporting an issue on github",
                        action='store_true')
    parser.add_argument('--format', type=str,
                        help="format of the output image",
                        default="png")
    # Hash bypass options
    parser.add_argument('--hash-weight', type=float,
                        help='weight for perceptual hash manipulation loss (0=disabled)',
                        default=0.0)
    parser.add_argument('--min-hash-distance', type=float,
                        help='target minimum hash distance in bits',
                        default=10.0)
    # JPEG robustness options
    parser.add_argument('--jpeg-quality', type=int,
                        help='JPEG quality for robustness training (0=disabled, 75 recommended)',
                        default=0)
    # EoT options
    parser.add_argument('--eot-samples', type=int,
                        help='number of EoT transformation samples (0=disabled, 4 recommended)',
                        default=0)
    # LPIPS options
    parser.add_argument('--lpips-weight', type=float,
                        help='weight for LPIPS perceptual loss (0=disabled, 0.5 recommended)',
                        default=0.0)
    # Anti-AI detection options (Reality Defender evasion)
    parser.add_argument('--anti-detection', type=str,
                        help='anti-AI detection strength: none, low, medium, high',
                        choices=['none', 'low', 'medium', 'high'],
                        default='none')
    parser.add_argument('--anti-detection-weight', type=float,
                        help='weight for anti-detection loss in optimization (0=disabled, 10 recommended)',
                        default=0.0)
    # Metadata manipulation options
    parser.add_argument('--randomize-metadata', action='store_true',
                        help='randomize EXIF metadata to appear as natural photo')
    parser.add_argument('--strip-metadata', action='store_true',
                        help='strip all metadata (like social media download)')
    parser.add_argument('--metadata-phone-type', type=str,
                        help='phone type for metadata: iphone, samsung, google, oneplus, random',
                        choices=['iphone', 'samsung', 'google', 'oneplus', 'random'],
                        default='random')

    args = parser.parse_args(argv[1:])

    assert args.format in ['png', 'jpg', 'jpeg']
    if args.format == 'jpg':
        args.format = 'jpeg'

    # Set default robustness parameters for platform mode
    hash_weight = args.hash_weight
    jpeg_quality = args.jpeg_quality
    eot_samples = args.eot_samples
    lpips_weight = args.lpips_weight
    anti_detection = args.anti_detection
    anti_detection_weight = args.anti_detection_weight
    randomize_metadata = args.randomize_metadata
    strip_metadata = args.strip_metadata
    metadata_phone_type = args.metadata_phone_type

    if args.mode == 'platform':
        # Enable all robustness features with recommended defaults
        if hash_weight == 0.0:
            hash_weight = 100.0
            print("Platform mode: enabling hash bypass (weight=100)")
        if jpeg_quality == 0:
            jpeg_quality = 75
            print("Platform mode: enabling JPEG robustness (quality=75)")
        if eot_samples == 0:
            eot_samples = 2
            print("Platform mode: enabling EoT (samples=2)")
        if lpips_weight == 0.0:
            lpips_weight = 0.5
            print("Platform mode: enabling LPIPS (weight=0.5)")
        if anti_detection == 'none':
            anti_detection = 'medium'
            anti_detection_weight = 10.0
            print("Platform mode: enabling anti-AI detection (strength=medium, weight=10)")
        if not randomize_metadata:
            randomize_metadata = True
            print("Platform mode: enabling metadata randomization")

    image_paths = glob.glob(os.path.join(args.directory, "*"))
    image_paths = [path for path in image_paths if "_cloaked" not in path.split("/")[-1]]

    protector = Fawkes(args.feature_extractor, args.gpu, args.batch_size, mode=args.mode)

    protector.run_protection(image_paths, th=args.th, sd=args.sd, lr=args.lr,
                             max_step=args.max_step,
                             batch_size=args.batch_size, format=args.format,
                             separate_target=args.separate_target, debug=args.debug, no_align=args.no_align,
                             hash_weight=hash_weight, min_hash_distance=args.min_hash_distance,
                             jpeg_quality=jpeg_quality, eot_samples=eot_samples,
                             lpips_weight=lpips_weight,
                             anti_detection=anti_detection, anti_detection_weight=anti_detection_weight,
                             randomize_metadata=randomize_metadata, strip_metadata=strip_metadata,
                             metadata_phone_type=metadata_phone_type,
                             output_dir=args.output_dir)


if __name__ == '__main__':
    main(*sys.argv)
