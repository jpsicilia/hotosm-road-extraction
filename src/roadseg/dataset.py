"""Tile dataset: RGB image + 5 px band mask at 256 px (D5), with D6 augmentations and sampling."""

from __future__ import annotations

import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

from .config import BAND_WIDTH_PX, CITY_SAMPLING_WEIGHT, TILE_SIZE, city_of
from .geometry import band_mask, centreline_map, orientation_map, parse_wkt

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image(data_dir: str, tile_id: str) -> np.ndarray:
    """uint8 (H, W, 3) RGB image from <data_dir>/images/<ID>.png."""
    with Image.open(os.path.join(data_dir, "images", f"{tile_id}.png")) as im:
        return np.asarray(im.convert("RGB"))


def normalise(image: np.ndarray) -> np.ndarray:
    """uint8 or float [0, 1] (H, W, 3) -> float32 (3, H, W) normalised with ImageNet statistics."""
    x = image.astype(np.float32)
    if image.dtype == np.uint8:
        x /= 255.0
    return ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1).copy()


def dihedral(arr: np.ndarray, k: int) -> np.ndarray:
    """Apply one of the 8 dihedral transforms (k in 0..7) to the first two axes (H, W)."""
    out = np.rot90(arr, k % 4, axes=(0, 1))
    if k >= 4:
        out = out[:, ::-1]
    return out


def dihedral_geometry(geom, k: int, size: int = TILE_SIZE):
    """The polyline transform matching `dihedral` on the mask array (tested against it)."""
    import shapely

    for _ in range(k % 4):  # np.rot90 counter-clockwise on the array: (x, y) -> (y, size - x)
        geom = shapely.transform(geom, lambda c: np.stack([c[:, 1], size - c[:, 0]], axis=1))
    if k >= 4:  # then a horizontal flip: x -> size - x
        geom = shapely.transform(geom, lambda c: np.stack([size - c[:, 0], c[:, 1]], axis=1))
    return geom


def inverse_dihedral(arr: np.ndarray, k: int) -> np.ndarray:
    out = arr[:, ::-1] if k >= 4 else arr
    return np.rot90(out, -(k % 4), axes=(0, 1))


def colour_jitter(
    image: np.ndarray,
    rng: np.random.Generator,
    brightness: float = 0.2,
    contrast: float = 0.2,
    saturation: float = 0.2,
    hue_shift: float = 0.03,
) -> np.ndarray:
    """Random brightness / contrast / saturation and a small per-channel shift. Float [0, 1] out."""
    x = image.astype(np.float32) / 255.0
    x = x * rng.uniform(1 - brightness, 1 + brightness)
    mean = x.mean()
    x = (x - mean) * rng.uniform(1 - contrast, 1 + contrast) + mean
    grey = x.mean(axis=2, keepdims=True)
    x = (x - grey) * rng.uniform(1 - saturation, 1 + saturation) + grey
    x = x + rng.uniform(-hue_shift, hue_shift, size=3).astype(np.float32)
    return np.clip(x, 0.0, 1.0)


class TileDataset(Dataset):
    """Yields dicts with `image` (3, H, W) float32, `mask` (1, H, W) float32, `id`, `mpp`.

    labels: dict ID -> WKT (None for test-time datasets, in which case `mask` is omitted).
    augment: D6 augmentations (random dihedral transform applied to image and mask, colour jitter).
    orientation_classes: E09, also yield `orient` (H, W) int64 road orientation classes (0 = off),
    computed from the transformed polyline so that augmentation keeps directions right.
    line_sigma > 0: E14, also yield `line` (1, H, W) float32 soft centre line (Gaussian of the distance, sigma px).
    """

    def __init__(
        self,
        data_dir: str,
        ids: list[str],
        mpps: dict[str, float],
        labels: dict[str, str] | None = None,
        augment: bool = False,
        band_width: float = BAND_WIDTH_PX,
        seed: int = 0,
        cache_masks: bool = True,
        orientation_classes: int = 0,
        line_sigma: float = 0.0,
    ):
        self.data_dir = data_dir
        self.ids = list(ids)
        self.mpps = mpps
        self.labels = labels
        self.augment = augment
        self.band_width = band_width
        self.seed = seed
        self._masks: dict[str, np.ndarray] = {}
        self.cache_masks = cache_masks
        self.orientation_classes = orientation_classes
        self.line_sigma = line_sigma
        self._lines: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.ids)

    def mask(self, tile_id: str) -> np.ndarray:
        m = self._masks.get(tile_id)
        if m is None:
            m = band_mask(parse_wkt(self.labels[tile_id]), self.band_width, TILE_SIZE)
            if self.cache_masks:
                self._masks[tile_id] = m
        return m

    def __getitem__(self, i: int) -> dict:
        tile_id = self.ids[i]
        image = load_image(self.data_dir, tile_id)
        mask = self.mask(tile_id) if self.labels is not None else None
        line = None
        if mask is not None and self.line_sigma > 0:
            line = self._lines.get(tile_id)
            if line is None:
                line = centreline_map(parse_wkt(self.labels[tile_id]), self.line_sigma, TILE_SIZE)
                if self.cache_masks:
                    self._lines[tile_id] = line
        k = 0
        if self.augment:
            # Seeded from torch so that DataLoader workers (seeded by torch) stay reproducible.
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            k = int(rng.integers(8))
            image = dihedral(image, k)
            if mask is not None:
                mask = dihedral(mask, k)
            if line is not None:
                line = dihedral(line, k)
            image = colour_jitter(image, rng)
        out = {
            "image": torch.from_numpy(normalise(np.ascontiguousarray(image))),
            "id": tile_id,
            "mpp": float(self.mpps[tile_id]),
        }
        if mask is not None:
            out["mask"] = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32)[None])
            if line is not None:
                out["line"] = torch.from_numpy(np.ascontiguousarray(line, dtype=np.float32)[None])
            if self.orientation_classes:
                geom = dihedral_geometry(parse_wkt(self.labels[tile_id]), k)
                out["orient"] = torch.from_numpy(
                    orientation_map(geom, self.band_width, TILE_SIZE, self.orientation_classes)
                )
        return out


def city_sampler(
    ids: list[str],
    mpps: dict[str, float],
    num_samples: int | None = None,
    weights: dict[str, float] | None = CITY_SAMPLING_WEIGHT,
    seed: int = 0,
) -> WeightedRandomSampler:
    """D6: sample tiles with replacement, weighted by city. weights=None: uniform (E15, D6 off)."""
    w = torch.tensor([1.0 if weights is None else weights[city_of(mpps[i])] for i in ids], dtype=torch.double)
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(w, num_samples or len(ids), replacement=True, generator=g)


class MixedBatchSampler(torch.utils.data.Sampler):
    """E10: batches of `batch_size` indices into ConcatDataset([main, extra]): `extra_per_batch` drawn uniformly
    (with replacement) from the extra dataset (indices offset by `main_size`), the rest from `main_sampler`
    (our city-weighted sampler, which must yield num_batches * (batch_size - extra_per_batch) indices).
    The number of batches per epoch is fixed, so the total number of iterations matches a run without extras."""

    def __init__(
        self,
        main_sampler,
        main_size: int,
        extra_size: int,
        batch_size: int,
        extra_per_batch: int,
        num_batches: int,
        seed: int = 0,
    ):
        if not 0 < extra_per_batch < batch_size:
            raise ValueError("extra_per_batch must be between 1 and batch_size - 1")
        self.main_sampler, self.main_size, self.extra_size = main_sampler, main_size, extra_size
        self.batch_size, self.extra_per_batch, self.num_batches = batch_size, extra_per_batch, num_batches
        self.generator = torch.Generator().manual_seed(seed + 1)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        n_main = self.batch_size - self.extra_per_batch
        main = list(self.main_sampler)
        if len(main) < self.num_batches * n_main:
            raise ValueError("main sampler yields too few indices for the requested batches")
        for b in range(self.num_batches):
            extra = torch.randint(0, self.extra_size, (self.extra_per_batch,), generator=self.generator)
            yield main[b * n_main : (b + 1) * n_main] + [self.main_size + int(e) for e in extra]
