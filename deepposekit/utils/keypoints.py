# -*- coding: utf-8 -*-
# Copyright 2018-2019 Jacob M. Graving <jgraving@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#    http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import cv2
import numpy as np

MACHINE_EPSILON = np.finfo(np.float64).eps
MISSING_KEYPOINT = -99999

__all__ = [
    "draw_confidence_maps",
    "draw_confidence_map",
    "graph_to_edges",
    "draw_keypoints",
    "draw_graph",
    "numpy_to_imgaug",
    "imgaug_to_numpy",
    "keypoint_errors",
    "normalize_missing_keypoints",
    "missing_keypoints",
]


def missing_keypoints(points):
    """Return a boolean mask of missing pairs in untransformed annotations."""
    points = np.asarray(points)
    return (
        ~np.isfinite(points).all(axis=-1)
        | (points == -1).all(axis=-1)
        | (points == MISSING_KEYPOINT).any(axis=-1)
    )


def normalize_missing_keypoints(points):
    """Canonicalize missing annotation pairs before any geometric transforms."""
    points = np.asarray(points)
    result = points.astype(np.result_type(points.dtype, np.float32), copy=True)
    result[missing_keypoints(points)] = MISSING_KEYPOINT
    return result


def graph_to_edges(graph):
    """Resolve each keypoint to its component root in an annotation skeleton."""
    parents = np.asarray(graph)
    if (
        parents.ndim != 1
        or parents.dtype.kind not in "iuf"
        or np.any((parents < -1) | (parents >= parents.size))
        or not np.all(parents == np.trunc(parents))
    ):
        raise ValueError("Skeleton parents must be valid keypoint indices or -1 for a root")

    roots = np.full(parents.size, -1, dtype=np.intp)
    for keypoint in range(parents.size):
        trail = set()
        current = keypoint
        while roots[current] == -1 and parents[current] != -1:
            if current in trail:
                raise ValueError(
                    f"Skeleton parent graph contains a cycle at keypoint {current}. "
                    "Each component needs a root with parent -1."
                )
            trail.add(current)
            current = int(parents[current])
        root = current if roots[current] == -1 else roots[current]
        roots[current] = root
        for node in trail:
            roots[node] = root

    edges = graph.copy()
    for keypoint, root in enumerate(roots):
        edges[keypoint] = int(root)
    return edges

def draw_graph(keypoints, height, width, output_shape, graph, sigma=1, linewidth=1):
    # One channel for each edge
    missing = (np.asarray(keypoints) == MISSING_KEYPOINT).all(axis=-1)
    edge_labels = graph_to_edges(graph)
    labels = np.unique(edge_labels)
    out_height = output_shape[0]
    out_width = output_shape[1]
    sigma *= height / out_height
    output_shape = (out_height, out_width, labels.shape[0])
    confidence = np.zeros(output_shape, dtype=np.float64)
    edge_confidence_list = []
    for idx, label in enumerate(labels):
        lines = graph[edge_labels == label]
        lines_idx = np.where(edge_labels == label)[0]
        edge_confidence = np.zeros((out_height, out_width, lines.shape[0]))
        zeros = np.zeros((height, width, 1), dtype=np.uint8)
        for jdx, (line_idx, line) in enumerate(zip(lines_idx, lines)):
            if line >= 0 and not (missing[line_idx] or missing[line]):
                pt1 = keypoints[line_idx]
                pt2 = keypoints[line]
                line_map = cv2.line(
                    zeros.copy(),
                    (int(pt1[0]), int(pt1[1])),
                    (int(pt2[0]), int(pt2[1])),
                    1,
                    linewidth,
                    lineType=cv2.LINE_AA,
                )
                blurred = cv2.GaussianBlur(
                    line_map.astype(np.float64), (height + 1, width + 1), sigma
                )
                resized = cv2.resize(blurred, (out_width, out_height)) + MACHINE_EPSILON
                edge_confidence[..., jdx] = resized
        edge_confidence = edge_confidence[..., lines >= 0]
        edge_confidence_list.append(edge_confidence)
        confidence[..., idx] = edge_confidence.sum(-1)
    edge_confidence = np.concatenate(edge_confidence_list, -1)
    confidence = np.concatenate((confidence, edge_confidence), -1)
    return confidence


def draw_keypoints(keypoints, height, width, output_shape, sigma=1, normalize=True):
    missing = (np.asarray(keypoints) == MISSING_KEYPOINT).all(axis=-1)
    keypoints = keypoints.copy()
    n_keypoints = keypoints.shape[0]
    out_height = output_shape[0]
    out_width = output_shape[1]
    keypoints[:, 1] *= out_height / height
    keypoints[:, 0] *= out_width / width
    confidence = np.zeros((out_height, out_width, n_keypoints))
    xv = np.arange(out_width)
    yv = np.arange(out_height)
    xx, yy = np.meshgrid(xv, yv)
    for idx in range(n_keypoints):
        if missing[idx]:
            continue
        keypoint = keypoints[idx]
        gaussian = (yy - keypoint[1]) ** 2
        gaussian += (xx - keypoint[0]) ** 2
        gaussian *= -1
        gaussian /= 2 * sigma ** 2
        gaussian = np.exp(gaussian)
        confidence[..., idx] = gaussian
    if not normalize:
        confidence /= sigma * np.sqrt(2 * np.pi)
    return confidence


def draw_confidence_map(
    image, keypoints, graph=None, output_shape=None, use_graph=True, sigma=1
):
    height = image.shape[0]
    width = image.shape[1]

    if not output_shape:
        output_shape = image.shape[:2]
    keypoints_confidence = draw_keypoints(keypoints, height, width, output_shape, sigma)
    if use_graph and isinstance(graph, np.ndarray):
        edge_confidence = draw_graph(
            keypoints, height, width, output_shape, graph, sigma
        )
        sum_keypoints = keypoints_confidence.sum(-1, keepdims=True)
        idx = np.unique(graph_to_edges(graph)).shape[0]
        sum_edges = edge_confidence[..., :idx].sum(-1, keepdims=True)
        sum_edges_keypoints = np.concatenate((sum_edges, sum_keypoints), -1)
        sum_edges_keypoints = sum_edges_keypoints.sum(-1, keepdims=True)

        confidence = (
            keypoints_confidence,
            edge_confidence,
            sum_edges,
            sum_edges_keypoints,
        )
        confidence = np.concatenate(confidence, -1)
    else:
        confidence = keypoints_confidence

    return confidence


def draw_confidence_maps(
    images, keypoints, graph=None, output_shape=None, use_graph=True, sigma=1
):
    n_samples = keypoints.shape[0]
    confidence_maps = []
    for idx in range(n_samples):
        confidence = draw_confidence_map(
            images[idx], keypoints[idx], graph, output_shape, use_graph, sigma
        )
        confidence_maps.append(confidence)
    confidence_maps = np.stack(confidence_maps)

    return confidence_maps


def training_confidence_maps(
    images, keypoints, graph, output_shape, use_graph, sigma, graph_scale, *, dtype
):
    """Draw and scale training targets before casting once for device transfer."""
    maps = draw_confidence_maps(images, keypoints, graph, output_shape, use_graph, sigma)
    maps *= 255
    if use_graph:
        maps[..., keypoints.shape[1]:] *= graph_scale
    return maps.astype(dtype, copy=False)


def numpy_to_imgaug(image, keypoints):
    """Returns imgaug keypoints"""
    import imgaug as ia

    keypoints_list = []
    for keypoint in keypoints:
        keypoints_list.append(ia.Keypoint(x=keypoint[0], y=keypoint[1]))
    keypoints = ia.KeypointsOnImage(keypoints_list, shape=image.shape)

    return keypoints


def imgaug_to_numpy(keypoints):
    """Returns numpy keypoints"""
    keypoints_list = []
    for keypoint in keypoints.keypoints:
        keypoints_list.append([keypoint.x, keypoint.y])
    keypoints = np.stack(keypoints_list)
    return keypoints


def keypoint_errors(y_true, y_pred):
    y_error = y_true - y_pred

    euclidean = np.sqrt(np.sum(y_error ** 2, axis=-1))
    mae = np.mean(np.abs(y_error), axis=-1)
    mse = np.mean(y_error ** 2, axis=-1)
    rmse = np.sqrt(mse)

    return [y_error, euclidean, mae, mse, rmse]
