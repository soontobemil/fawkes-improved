#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Date    : 2024
# @Author  : Privacy Research
# @Description : EXIF metadata manipulation for privacy protection

"""
EXIF Metadata Manipulation Module

This module provides functionality to read, modify, randomize, and strip
EXIF metadata from images. This is important for privacy protection because:

1. EXIF data can reveal the device used to take the photo
2. GPS coordinates can expose location
3. Timestamps can be used for tracking
4. Software tags can reveal if an image was edited
5. Consistent metadata patterns can be used for fingerprinting

Platforms may analyze metadata to:
- Detect photos from the same device across accounts
- Identify edited/manipulated images
- Verify photo authenticity
- Track user behavior patterns
"""

import os
import random
import datetime
from io import BytesIO
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
import struct

# Common smartphone camera models for realistic metadata
PHONE_MODELS = {
    'iphone': {
        'Apple': [
            ('iPhone 15 Pro Max', 'Apple', '17.0'),
            ('iPhone 15 Pro', 'Apple', '17.0'),
            ('iPhone 15', 'Apple', '17.0'),
            ('iPhone 14 Pro Max', 'Apple', '16.0'),
            ('iPhone 14 Pro', 'Apple', '16.0'),
            ('iPhone 14', 'Apple', '16.0'),
            ('iPhone 13 Pro Max', 'Apple', '15.0'),
            ('iPhone 13 Pro', 'Apple', '15.0'),
            ('iPhone 13', 'Apple', '15.0'),
            ('iPhone 12 Pro Max', 'Apple', '14.0'),
            ('iPhone 12 Pro', 'Apple', '14.0'),
            ('iPhone 12', 'Apple', '14.0'),
            ('iPhone 11 Pro Max', 'Apple', '13.0'),
            ('iPhone 11 Pro', 'Apple', '13.0'),
            ('iPhone 11', 'Apple', '13.0'),
        ]
    },
    'samsung': {
        'Samsung': [
            ('SM-S928B', 'Samsung', 'Galaxy S24 Ultra'),
            ('SM-S926B', 'Samsung', 'Galaxy S24+'),
            ('SM-S921B', 'Samsung', 'Galaxy S24'),
            ('SM-S918B', 'Samsung', 'Galaxy S23 Ultra'),
            ('SM-S916B', 'Samsung', 'Galaxy S23+'),
            ('SM-S911B', 'Samsung', 'Galaxy S23'),
            ('SM-G998B', 'Samsung', 'Galaxy S21 Ultra'),
            ('SM-G996B', 'Samsung', 'Galaxy S21+'),
            ('SM-G991B', 'Samsung', 'Galaxy S21'),
            ('SM-N986B', 'Samsung', 'Galaxy Note 20 Ultra'),
            ('SM-A546B', 'Samsung', 'Galaxy A54'),
            ('SM-A536B', 'Samsung', 'Galaxy A53'),
        ]
    },
    'google': {
        'Google': [
            ('Pixel 8 Pro', 'Google', 'Android 14'),
            ('Pixel 8', 'Google', 'Android 14'),
            ('Pixel 7 Pro', 'Google', 'Android 13'),
            ('Pixel 7', 'Google', 'Android 13'),
            ('Pixel 6 Pro', 'Google', 'Android 12'),
            ('Pixel 6', 'Google', 'Android 12'),
        ]
    },
    'oneplus': {
        'OnePlus': [
            ('OnePlus 12', 'OnePlus', 'OxygenOS 14'),
            ('OnePlus 11', 'OnePlus', 'OxygenOS 13'),
            ('OnePlus 10 Pro', 'OnePlus', 'OxygenOS 12'),
            ('OnePlus 9 Pro', 'OnePlus', 'OxygenOS 11'),
        ]
    }
}

# EXIF tag IDs
EXIF_TAGS = {
    'Make': 0x010F,
    'Model': 0x0110,
    'Orientation': 0x0112,
    'XResolution': 0x011A,
    'YResolution': 0x011B,
    'ResolutionUnit': 0x0128,
    'Software': 0x0131,
    'DateTime': 0x0132,
    'YCbCrPositioning': 0x0213,
    'ExifOffset': 0x8769,
    'GPSInfo': 0x8825,
}

EXIF_IFD_TAGS = {
    'ExposureTime': 0x829A,
    'FNumber': 0x829D,
    'ExposureProgram': 0x8822,
    'ISOSpeedRatings': 0x8827,
    'ExifVersion': 0x9000,
    'DateTimeOriginal': 0x9003,
    'DateTimeDigitized': 0x9004,
    'ShutterSpeedValue': 0x9201,
    'ApertureValue': 0x9202,
    'BrightnessValue': 0x9203,
    'ExposureBiasValue': 0x9204,
    'MeteringMode': 0x9207,
    'Flash': 0x9209,
    'FocalLength': 0x920A,
    'SubsecTimeOriginal': 0x9291,
    'SubsecTimeDigitized': 0x9292,
    'ColorSpace': 0xA001,
    'PixelXDimension': 0xA002,
    'PixelYDimension': 0xA003,
    'SensingMethod': 0xA217,
    'SceneType': 0xA301,
    'ExposureMode': 0xA402,
    'WhiteBalance': 0xA403,
    'FocalLengthIn35mmFilm': 0xA405,
    'SceneCaptureType': 0xA406,
    'LensSpecification': 0xA432,
    'LensMake': 0xA433,
    'LensModel': 0xA434,
}


def read_exif(image_path):
    """Read EXIF metadata from an image file.

    Args:
        image_path: Path to the image file

    Returns:
        Dictionary of EXIF tag names to values
    """
    try:
        img = Image.open(image_path)
        exif_data = img._getexif()

        if exif_data is None:
            return {}

        exif_dict = {}
        for tag_id, value in exif_data.items():
            tag_name = TAGS.get(tag_id, tag_id)
            exif_dict[tag_name] = value

        return exif_dict
    except Exception as e:
        print(f"Error reading EXIF: {e}")
        return {}


def strip_exif(image_path, output_path=None):
    """Remove all EXIF metadata from an image.

    Args:
        image_path: Path to input image
        output_path: Path for output image (default: overwrite input)

    Returns:
        Path to the output image
    """
    if output_path is None:
        output_path = image_path

    try:
        img = Image.open(image_path)

        # Create new image without EXIF
        data = list(img.getdata())
        img_no_exif = Image.new(img.mode, img.size)
        img_no_exif.putdata(data)

        # Determine format
        fmt = image_path.lower().split('.')[-1]
        if fmt == 'jpg':
            fmt = 'jpeg'

        img_no_exif.save(output_path, fmt.upper())
        return output_path

    except Exception as e:
        print(f"Error stripping EXIF: {e}")
        return None


def generate_random_datetime(days_back_range=(1, 365)):
    """Generate a random datetime within a specified range.

    Args:
        days_back_range: Tuple of (min_days, max_days) before today

    Returns:
        datetime object
    """
    days_back = random.randint(days_back_range[0], days_back_range[1])
    hours = random.randint(8, 22)  # Realistic hours (8 AM - 10 PM)
    minutes = random.randint(0, 59)
    seconds = random.randint(0, 59)

    dt = datetime.datetime.now() - datetime.timedelta(days=days_back)
    dt = dt.replace(hour=hours, minute=minutes, second=seconds)

    return dt


def format_exif_datetime(dt):
    """Format datetime for EXIF.

    Args:
        dt: datetime object

    Returns:
        String in EXIF datetime format
    """
    return dt.strftime("%Y:%m:%d %H:%M:%S")


def get_random_phone_model(brand=None):
    """Get a random phone model for EXIF data.

    Args:
        brand: Optional brand name ('iphone', 'samsung', 'google', 'oneplus')
               If None, picks randomly

    Returns:
        Tuple of (model, make, software)
    """
    if brand is None:
        brand = random.choice(list(PHONE_MODELS.keys()))

    brand = brand.lower()
    if brand not in PHONE_MODELS:
        brand = random.choice(list(PHONE_MODELS.keys()))

    brand_data = PHONE_MODELS[brand]
    make = list(brand_data.keys())[0]
    models = brand_data[make]

    return random.choice(models)


def generate_camera_settings():
    """Generate realistic camera settings for EXIF.

    Returns:
        Dictionary of camera setting EXIF values
    """
    # Realistic smartphone camera settings
    settings = {
        'ExposureTime': random.choice([
            (1, 30), (1, 60), (1, 100), (1, 125), (1, 250),
            (1, 500), (1, 1000), (1, 2000), (1, 4000)
        ]),
        'FNumber': random.choice([
            (18, 10), (20, 10), (22, 10), (24, 10), (28, 10)  # f/1.8, f/2.0, etc.
        ]),
        'ISOSpeedRatings': random.choice([
            50, 100, 125, 160, 200, 250, 320, 400, 500, 640, 800, 1000
        ]),
        'FocalLength': random.choice([
            (26, 10), (28, 10), (35, 10), (50, 10), (77, 10)  # 2.6mm, 2.8mm, etc.
        ]),
        'FocalLengthIn35mmFilm': random.choice([24, 26, 28, 35, 50, 77]),
        'Flash': 0,  # No flash
        'MeteringMode': random.choice([1, 2, 3, 5]),  # Average, CenterWeighted, Spot, Multi
        'ExposureProgram': 2,  # Normal program
        'ExposureMode': 0,  # Auto
        'WhiteBalance': 0,  # Auto
        'SceneCaptureType': 0,  # Standard
        'ColorSpace': 1,  # sRGB
    }

    return settings


class MetadataManipulator:
    """Class for manipulating image EXIF metadata."""

    def __init__(self):
        """Initialize the metadata manipulator."""
        self.piexif_available = False
        try:
            import piexif
            self.piexif = piexif
            self.piexif_available = True
        except ImportError:
            print("Warning: piexif not installed. Using basic metadata manipulation.")
            print("Install with: pip install piexif")

    def randomize_metadata(self, image_path, output_path=None, phone_brand=None,
                           custom_datetime=None, days_back_range=(1, 365)):
        """Randomize EXIF metadata with realistic values.

        Args:
            image_path: Path to input image
            output_path: Path for output image (default: overwrite input)
            phone_brand: Specific phone brand or None for random
            custom_datetime: Specific datetime or None for random
            days_back_range: Range for random date generation

        Returns:
            Path to output image
        """
        if output_path is None:
            output_path = image_path

        if not self.piexif_available:
            return self._basic_randomize(image_path, output_path)

        return self._piexif_randomize(image_path, output_path, phone_brand,
                                       custom_datetime, days_back_range)

    def _basic_randomize(self, image_path, output_path):
        """Basic metadata randomization without piexif."""
        # Just strip all metadata and save
        return strip_exif(image_path, output_path)

    def _piexif_randomize(self, image_path, output_path, phone_brand,
                          custom_datetime, days_back_range):
        """Full metadata randomization using piexif."""
        try:
            img = Image.open(image_path)

            # Get random phone model
            model, make, software = get_random_phone_model(phone_brand)

            # Get datetime
            if custom_datetime is None:
                dt = generate_random_datetime(days_back_range)
            else:
                dt = custom_datetime

            dt_str = format_exif_datetime(dt)
            subsec = str(random.randint(0, 999999)).zfill(6)

            # Get camera settings
            settings = generate_camera_settings()

            # Build EXIF dictionary
            exif_dict = {
                '0th': {
                    self.piexif.ImageIFD.Make: make,
                    self.piexif.ImageIFD.Model: model,
                    self.piexif.ImageIFD.Software: software,
                    self.piexif.ImageIFD.DateTime: dt_str,
                    self.piexif.ImageIFD.Orientation: 1,
                    self.piexif.ImageIFD.XResolution: (72, 1),
                    self.piexif.ImageIFD.YResolution: (72, 1),
                    self.piexif.ImageIFD.ResolutionUnit: 2,
                },
                'Exif': {
                    self.piexif.ExifIFD.DateTimeOriginal: dt_str,
                    self.piexif.ExifIFD.DateTimeDigitized: dt_str,
                    self.piexif.ExifIFD.SubSecTimeOriginal: subsec,
                    self.piexif.ExifIFD.SubSecTimeDigitized: subsec,
                    self.piexif.ExifIFD.ExposureTime: settings['ExposureTime'],
                    self.piexif.ExifIFD.FNumber: settings['FNumber'],
                    self.piexif.ExifIFD.ISOSpeedRatings: settings['ISOSpeedRatings'],
                    self.piexif.ExifIFD.FocalLength: settings['FocalLength'],
                    self.piexif.ExifIFD.FocalLengthIn35mmFilm: settings['FocalLengthIn35mmFilm'],
                    self.piexif.ExifIFD.Flash: settings['Flash'],
                    self.piexif.ExifIFD.MeteringMode: settings['MeteringMode'],
                    self.piexif.ExifIFD.ExposureProgram: settings['ExposureProgram'],
                    self.piexif.ExifIFD.ExposureMode: settings['ExposureMode'],
                    self.piexif.ExifIFD.WhiteBalance: settings['WhiteBalance'],
                    self.piexif.ExifIFD.SceneCaptureType: settings['SceneCaptureType'],
                    self.piexif.ExifIFD.ColorSpace: settings['ColorSpace'],
                    self.piexif.ExifIFD.PixelXDimension: img.width,
                    self.piexif.ExifIFD.PixelYDimension: img.height,
                    self.piexif.ExifIFD.LensMake: make,
                    self.piexif.ExifIFD.LensModel: f"{model} back camera",
                },
                'GPS': {},  # No GPS data for privacy
                '1st': {},
                'thumbnail': None
            }

            # Dump EXIF to bytes
            exif_bytes = self.piexif.dump(exif_dict)

            # Save with new EXIF
            fmt = image_path.lower().split('.')[-1]
            if fmt == 'jpg':
                fmt = 'jpeg'

            img.save(output_path, fmt.upper(), exif=exif_bytes, quality=95)
            return output_path

        except Exception as e:
            print(f"Error in piexif randomization: {e}")
            return self._basic_randomize(image_path, output_path)

    def set_custom_metadata(self, image_path, output_path=None,
                            make=None, model=None, software=None,
                            datetime_str=None, gps_coords=None):
        """Set custom EXIF metadata values.

        Args:
            image_path: Path to input image
            output_path: Path for output image
            make: Camera manufacturer (e.g., 'Apple', 'Samsung')
            model: Camera model (e.g., 'iPhone 15 Pro')
            software: Software version
            datetime_str: Datetime string in format "YYYY:MM:DD HH:MM:SS"
            gps_coords: Tuple of (latitude, longitude) or None to remove GPS

        Returns:
            Path to output image
        """
        if output_path is None:
            output_path = image_path

        if not self.piexif_available:
            print("piexif required for custom metadata")
            return strip_exif(image_path, output_path)

        try:
            img = Image.open(image_path)

            # Start with existing EXIF or empty dict
            try:
                exif_dict = self.piexif.load(img.info.get('exif', b''))
            except:
                exif_dict = {'0th': {}, 'Exif': {}, 'GPS': {}, '1st': {}, 'thumbnail': None}

            # Update values if provided
            if make:
                exif_dict['0th'][self.piexif.ImageIFD.Make] = make
            if model:
                exif_dict['0th'][self.piexif.ImageIFD.Model] = model
            if software:
                exif_dict['0th'][self.piexif.ImageIFD.Software] = software
            if datetime_str:
                exif_dict['0th'][self.piexif.ImageIFD.DateTime] = datetime_str
                exif_dict['Exif'][self.piexif.ExifIFD.DateTimeOriginal] = datetime_str
                exif_dict['Exif'][self.piexif.ExifIFD.DateTimeDigitized] = datetime_str

            if gps_coords is None:
                # Remove GPS data
                exif_dict['GPS'] = {}
            elif gps_coords:
                # Set GPS data (advanced - requires proper formatting)
                lat, lon = gps_coords
                exif_dict['GPS'] = self._format_gps(lat, lon)

            # Dump and save
            exif_bytes = self.piexif.dump(exif_dict)

            fmt = image_path.lower().split('.')[-1]
            if fmt == 'jpg':
                fmt = 'jpeg'

            img.save(output_path, fmt.upper(), exif=exif_bytes, quality=95)
            return output_path

        except Exception as e:
            print(f"Error setting custom metadata: {e}")
            return None

    def _format_gps(self, lat, lon):
        """Format GPS coordinates for EXIF.

        Args:
            lat: Latitude (positive = North, negative = South)
            lon: Longitude (positive = East, negative = West)

        Returns:
            Dictionary of GPS EXIF values
        """
        def to_deg_min_sec(value):
            """Convert decimal degrees to (degrees, minutes, seconds) tuple."""
            value = abs(value)
            deg = int(value)
            min_float = (value - deg) * 60
            min_int = int(min_float)
            sec = (min_float - min_int) * 60
            return ((deg, 1), (min_int, 1), (int(sec * 100), 100))

        gps_dict = {
            self.piexif.GPSIFD.GPSLatitudeRef: 'N' if lat >= 0 else 'S',
            self.piexif.GPSIFD.GPSLatitude: to_deg_min_sec(lat),
            self.piexif.GPSIFD.GPSLongitudeRef: 'E' if lon >= 0 else 'W',
            self.piexif.GPSIFD.GPSLongitude: to_deg_min_sec(lon),
        }

        return gps_dict

    def copy_metadata(self, source_path, target_path, output_path=None):
        """Copy EXIF metadata from one image to another.

        Args:
            source_path: Path to source image (metadata source)
            target_path: Path to target image (to receive metadata)
            output_path: Path for output image

        Returns:
            Path to output image
        """
        if output_path is None:
            output_path = target_path

        if not self.piexif_available:
            print("piexif required for metadata copying")
            return None

        try:
            # Load source EXIF
            source_img = Image.open(source_path)
            source_exif = source_img.info.get('exif', None)

            if source_exif is None:
                print("Source image has no EXIF data")
                return None

            # Load target and save with source EXIF
            target_img = Image.open(target_path)

            fmt = target_path.lower().split('.')[-1]
            if fmt == 'jpg':
                fmt = 'jpeg'

            target_img.save(output_path, fmt.upper(), exif=source_exif, quality=95)
            return output_path

        except Exception as e:
            print(f"Error copying metadata: {e}")
            return None

    def strip_exif(self, image_path, output_path=None):
        """Strip all EXIF metadata from an image.

        Makes the image appear as if downloaded from social media
        (which typically strips all metadata).

        Args:
            image_path: Path to input image
            output_path: Path for output (default: overwrite)

        Returns:
            Path to output image
        """
        return strip_exif(image_path, output_path)


# Convenience functions
def randomize_image_metadata(image_path, output_path=None, phone_brand=None):
    """Randomize image metadata with realistic phone camera values.

    Args:
        image_path: Path to input image
        output_path: Path for output (default: overwrite)
        phone_brand: 'iphone', 'samsung', 'google', 'oneplus', or None for random

    Returns:
        Path to output image
    """
    manipulator = MetadataManipulator()
    return manipulator.randomize_metadata(image_path, output_path, phone_brand)


def strip_image_metadata(image_path, output_path=None):
    """Remove all metadata from an image.

    Args:
        image_path: Path to input image
        output_path: Path for output (default: overwrite)

    Returns:
        Path to output image
    """
    return strip_exif(image_path, output_path)


def set_image_metadata(image_path, output_path=None, **kwargs):
    """Set custom metadata on an image.

    Args:
        image_path: Path to input image
        output_path: Path for output
        **kwargs: Metadata values (make, model, software, datetime_str)

    Returns:
        Path to output image
    """
    manipulator = MetadataManipulator()
    return manipulator.set_custom_metadata(image_path, output_path, **kwargs)
