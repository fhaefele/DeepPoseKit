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

"""Tools for animal pose estimation."""

import os
from importlib import import_module

_KERAS_BACKEND_DEFAULTED = "KERAS_BACKEND" not in os.environ
os.environ.setdefault("KERAS_BACKEND", "torch")

__version__ = "0.6.0"

_EXPORTS = {
    "TrainingGenerator": ".io",
    "DataGenerator": ".io",
    "FlipAxis": ".augment.FlipAxis",
    "KMeansSampler": ".annotate.KMeansSampler",
    "VideoReader": ".io.video",
    "VideoWriter": ".io.video",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        value = getattr(import_module(_EXPORTS[name], __name__), name)
        globals()[name] = value
        return value
    if name in {"annotate", "augment", "callbacks", "io", "models", "utils"}:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(globals().keys() | _EXPORTS.keys())
