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

import os
from pathlib import Path

import cv2
import numpy as np


def _truncated_avi(path):
    """Check RIFF lengths, including the continuation chunks in OpenDML AVI."""
    if path.suffix.lower() != ".avi":
        return False
    with path.open("rb") as file:
        length = file.seek(0, os.SEEK_END)
        offset = 0
        kind = b"AVI "
        while offset + 12 <= length:
            file.seek(offset)
            header = file.read(12)
            if header[:4] != b"RIFF" or header[8:] != kind:
                return False
            size = int.from_bytes(header[4:8], "little")
            if size < 4:
                return False
            end = offset + 8 + size
            if end > length:
                return True
            offset = end + (size % 2)
            kind = b"AVIX"
    return False


class OpenCVVideoReader:

    """Read OpenCV frames with optional Keras dataset support via subclassing."""

    def __init__(self, videopath, batch_size=1, gray=False):

        if not isinstance(videopath, str):
            raise TypeError("videopath must be str")
        if not os.path.exists(videopath):
            raise ValueError("file or path does not exist")
        super().__init__()
        self.videopath = videopath
        # Keep OpenCV's native object outside the Python dataset inheritance chain.
        self._capture = cv2.VideoCapture(videopath)
        self.batch_size = batch_size
        self.n_frames = int(self.get(cv2.CAP_PROP_FRAME_COUNT))
        self.idx = 0
        self.fps = self.get(cv2.CAP_PROP_FPS)
        self.height = int(self.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.width = int(self.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.finished = False
        self.gray = gray

    def __getattr__(self, name):
        # Preserve the VideoCapture methods previously exposed by inheritance.
        return getattr(object.__getattribute__(self, "_capture"), name)

    def read(self):
        """ Read one frame

        Returns
        -------
        frame: array
            Image is returned of the frame if a frame exists.
            Otherwise, return None.

        """
        ret, frame = self._capture.read()
        if ret:
            self.idx += 1
            if self.gray:
                frame = frame[..., 1][..., None]
            return frame
        else:
            self.finished = True
            return None

    def read_batch(self, batch_size=1, asarray=False):
        """ Read in a batch of frames.

        Parameters
        ----------
        batch_size: int, default 1
            Number of frames to pull from the video.

        asarray: bool, default False
            If True, stack the frames (in numpy).

        Returns
        -------
        frames: list or array
            A batch of frames from the video.

        """
        frames = []
        for idx in range(batch_size):
            frame = self.read()
            if not self.finished:
                frames.append(frame)
        empty = len(frames) == 0
        if asarray and not empty:
            frames = np.stack(frames)
        if not empty:
            return frames
        else:
            return

    def iter_batches(self):
        """Decode the remaining frames in batches and report truncated AVI input."""
        while (batch := self.read_batch(self.batch_size, asarray=True)) is not None:
            yield batch
        # Timing gaps can make the reported count exceed the decoded count.
        if self.n_frames > self.idx and _truncated_avi(Path(self.videopath)):
            raise OSError(
                f"Truncated AVI ended after {self.idx} of {self.n_frames} reported frames: {self.videopath}"
            )

    def close(self):
        """ Close the VideoReader.

        Returns
        -------
        bool
            Returns True if successfully closed.

        """
        self.release()
        return not self.isOpened()

    def __len__(self):
        return int(np.ceil(self.n_frames / float(self.batch_size)))

    def __getitem__(self, index):

        if not isinstance(index, (int, np.integer)):
            raise TypeError("Video batch index must be an integer")
        if not 0 <= index < len(self):
            raise IndexError(f"Video batch index out of range: {index}")
        start = index * self.batch_size
        if self.idx != start or self.finished:
            if not self.set(cv2.CAP_PROP_POS_FRAMES, start):
                raise OSError(f"Could not seek to frame {start} in {self.videopath}")
            self.idx = start
            self.finished = False
        frames = self.read_batch(self.batch_size, asarray=True)
        if frames is None:
            raise OSError(f"Could not read frame {start} in {self.videopath}")
        return frames

    def __next__(self):

        if self.finished:
            raise StopIteration
        frames = self.read_batch(self.batch_size, asarray=True)
        if frames is None:
            raise StopIteration
        return frames

    @property
    def current_frame(self):
        return int(self.get(cv2.CAP_PROP_POS_FRAMES))

    @property
    def current_time(self):
        return self.get(cv2.CAP_PROP_POS_MSEC)

    @property
    def percent_finished(self):
        return self.get(cv2.CAP_PROP_POS_AVI_RATIO) * 100
