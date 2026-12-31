"""Geometry shared by checkpoint readers and prediction decoders."""

from math import isfinite
from numbers import Integral

_MODEL_GEOMETRY = (
    "image_shape",
    "output_shape",
    "keypoints_shape",
    "n_output_channels",
    "downsample_factor",
    "output_sigma",
)
_SHAPE_FIELDS = {"image_shape", "output_shape", "keypoints_shape"}


def geometry(config):
    try:
        geometry = {
            key: tuple(config[key]) if key in _SHAPE_FIELDS else config[key]
            for key in _MODEL_GEOMETRY
        }
        image = geometry["image_shape"]
        output = geometry["output_shape"]
        keypoints = geometry["keypoints_shape"]
        channels = geometry["n_output_channels"]
        downsample = geometry["downsample_factor"]
        sigma = geometry["output_sigma"]
        if (
            len(image) != 3
            or len(output) != 2
            or len(keypoints) != 2
            or not all(
                isinstance(size, Integral) and not isinstance(size, bool) and size > 0
                for size in (*image, *output, *keypoints, channels)
            )
            or keypoints[1] != 2
            or keypoints[0] > channels
            or not isinstance(downsample, Integral)
            or isinstance(downsample, bool)
            or downsample < 0
            or isinstance(sigma, bool)
            or not isfinite(sigma)
            or sigma <= 0
        ):
            raise ValueError("invalid inference dimensions or decoder settings")
    except (TypeError, KeyError, ValueError) as error:
        raise ValueError(
            "Missing or invalid DeepPoseKit model geometry in checkpoint"
        ) from error
    if tuple(size >> downsample for size in image[:2]) != output:
        raise ValueError(
            f"DeepPoseKit downsample_factor {downsample} is inconsistent with "
            f"image shape {image[:2]} and heatmap shape {output}"
        )
    return geometry


def checkpoint_geometry(metadata):
    try:
        config = metadata["pose_model_config"]["config"]
        saved_generator = metadata["train_generator_config"]["config"]
    except (TypeError, KeyError) as error:
        raise ValueError("Missing or invalid DeepPoseKit checkpoint metadata") from error
    if not isinstance(config, dict) or not isinstance(config.get("subpixel"), bool):
        raise ValueError(
            "DeepPoseKit pose_model_config requires a boolean subpixel setting"
        )
    pose = geometry(config)
    if geometry(saved_generator) != pose:
        raise ValueError("DeepPoseKit pose and training-generator metadata disagree")
    return pose
