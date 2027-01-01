"""Keras-free batches from DeepPoseKit HDF5 annotations."""

import math
import warnings

import h5py
import numpy as np
import torch

from deepposekit.utils.io import epoch_order, read_skeleton_names, split_indices
from deepposekit.utils.keypoints import (
    MISSING_KEYPOINT, graph_to_edges, normalize_missing_keypoints, training_confidence_maps,
)

from .augmentation import augment


def _local_targets(images, keypoints, output_shape, sigma):
    """Draw only pixels that can survive the final float32 cast."""
    height, width = output_shape[:2]
    # Keep unusual sigma types and underflowing denominators on the reference
    # path. A window covering the entire output offers no spatial savings.
    if not (
        type(sigma) in (int, float)
        and 0 < sigma < max(height, width) / 15
        and sigma ** 2 >= np.finfo(float).tiny
    ):
        return None

    missing = (keypoints == MISSING_KEYPOINT).all(axis=-1)
    points = keypoints.copy()
    points[..., 1] *= height / images.shape[1]
    points[..., 0] *= width / images.shape[2]
    if not np.isfinite(points).all():
        return None

    # 255 * exp(-15**2 / 2) < 2**-150, half the smallest float32 subnormal.
    # Evaluate in float64 up to and including the scale, as in draw_keypoints.
    radius = math.ceil(15 * sigma)
    targets = np.zeros((len(images), height, width, points.shape[1]), np.float32)
    rows, cols = np.arange(height), np.arange(width)
    for sample, channel in zip(*np.nonzero(~missing)):
        x, y = points[sample, channel]
        col, row = math.floor(x), math.floor(y)
        left, right = max(0, col - radius), min(width, col + radius + 1)
        top, bottom = max(0, row - radius), min(height, row + radius + 1)
        if right <= left or bottom <= top:
            continue
        squared = (rows[top:bottom, None] - y) ** 2 + (cols[None, left:right] - x) ** 2
        targets[sample, top:bottom, left:right, channel] = (
            np.exp(-squared / (2 * sigma ** 2)) * 255
        )
    return targets


class PoseData:
    """Build training and validation batches for one checkpoint."""

    def __init__(
        self, annotations, metadata, *, validation_split, random_seed, shuffle,
        dataset="images", augmentation=None, device="cpu", fast_targets=False,
    ):
        if not 0 <= validation_split < 1:
            raise ValueError("validation_split must be >= 0 and < 1")
        self.annotations = annotations
        self.dataset = dataset
        self.shuffle = shuffle
        self.augmentation = (
            None if augmentation is None or augmentation.is_identity else augmentation
        )
        self.device = device
        self.fast_targets = fast_targets
        self.random_seed = random_seed
        self._rng = np.random.RandomState(random_seed)
        config = metadata["train_generator_config"]["config"]
        self.output_shape = tuple(config["output_shape"])
        self.output_sigma = config["output_sigma"]
        self.use_graph = config["use_graph"]
        self.graph_scale = config.get("graph_scale", 1.0)

        with h5py.File(annotations, "r") as file:
            images = file[dataset]
            n = len(images)
            count = config["keypoints_shape"][0]
            if (
                images.shape[1:] != tuple(config["image_shape"])
                or file["annotations"].shape != (n, count, 2)
                or file["annotated"].shape != (n, count)
                or file["skeleton"].shape != (count, 2)
            ):
                raise ValueError("Annotations do not match the checkpoint geometry")
            self._rows = np.flatnonzero(file["annotated"][:].all(axis=1))
            skeleton = file["skeleton"][:]
            self.skeleton = skeleton.tolist()
            self.skeleton_names = read_skeleton_names(file, count)
        if not self._rows.size:
            raise ValueError("No fully annotated images")
        for field in ("skeleton", "skeleton_names"):
            if field in config and config[field] != getattr(self, field):
                raise ValueError(f"Annotations do not match the checkpoint {field}")
        if "skeleton" not in config or "skeleton_names" not in config:
            warnings.warn(
                "Checkpoint has incomplete skeleton metadata. Use annotations "
                "with the original keypoint order.",
                stacklevel=2,
            )
        self.graph = skeleton[:, 0]
        self.swaps = skeleton[:, 1]
        if self.use_graph:
            if self.augmentation is not None:
                # A line to a missing endpoint can cross the image after a transform.
                raise ValueError("Native augmentation requires use_graph=False")
            graph_to_edges(self.graph)
            self.graph = self.graph.astype(np.intp, copy=False)
        channels = 2 * count + 2 if self.use_graph else count
        if config["n_output_channels"] != channels:
            raise ValueError("Target channels do not match the checkpoint geometry")

        self.n_validation = int(validation_split * len(self._rows))
        self.n_train = len(self._rows) - self.n_validation
        self.train_index, self.val_index = split_indices(
            np.arange(len(self._rows)), self.n_validation, self._rng
        )
        # TrainingGenerator shuffles once before probing the target channel
        # count and once after initialization, before its first __call__.
        if self.shuffle:
            self._order()
            self._order()

    def _order(self):
        return epoch_order(self.n_train, self.n_validation, self.shuffle, self._rng)

    def _targets(self, images, keypoints):
        if self.fast_targets and not self.use_graph:
            targets = _local_targets(images, keypoints, self.output_shape, self.output_sigma)
            if targets is not None:
                return targets
        return training_confidence_maps(
            images, keypoints, self.graph, self.output_shape, self.use_graph,
            self.output_sigma, self.graph_scale, dtype=np.float32,
        )

    def batches(self, batch_size, *, validation=False, start_batch=0, start_step=0):
        """Yield complete batches of NHWC images and one NHWC target for all heads."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        train, val = self._order()
        selected = self.val_index[val] if validation else self.train_index[train]
        rows = self._rows[selected]
        with h5py.File(self.annotations, "r") as file:
            images, points = file[self.dataset], file["annotations"]
            starts = range(start_batch * batch_size, len(rows) - batch_size + 1, batch_size)
            for step, start in enumerate(starts, start_step):
                # h5py fancy indexing requires strictly increasing indices.
                batch = rows[start:start + batch_size]
                x = np.stack([images[i] for i in batch])
                y = np.stack([points[i] for i in batch])
                y = normalize_missing_keypoints(y)
                if self.augmentation is not None and not validation:
                    inputs, y = augment(
                        x, y, self.swaps, self.augmentation,
                        seed=self.random_seed + step, device=self.device,
                    )
                else:
                    inputs = torch.from_numpy(x)
                # Confidence maps only need image dimensions. Keep device pixels in place.
                yield inputs, torch.from_numpy(self._targets(x, y))
