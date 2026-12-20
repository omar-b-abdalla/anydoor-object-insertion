"""Viewpoint-paired dataset for the identity-encoder LoRA.

Each sample is a (photo_a, photo_b) pair drawn from the same DreamBench
object — real multi-view photos, not synthesized augmentations. The
training pool is 18 DreamBench objects held out from the 12 used by
the StressDoor viewpoint-axis cases, leaving 197 unordered same-object
pairs across 93 photos.

Augmentation per image: random resized crop (scale >= 0.6) and random
horizontal flip. NO color/lighting jitter (rejected at CP1.5: would
re-introduce the synthetic-augmentation problem we pivoted away from).
ImageNet normalization is applied here so the encoder's forward path
sees pre-normalized tensors and we never have to thread the AnyDoor
FrozenDinoV2Encoder wrapper through training.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

import torch
from PIL import Image
from torchvision import transforms

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REFERENCES_ROOT = os.path.join(REPO_ROOT, "data", "stressdoor", "references")

# Held out from training: every DreamBench object used by a StressDoor
# viewpoint-axis case. The remaining 18 objects form the training pool.
VIEWPOINT_AXIS_HOLDOUT: tuple[str, ...] = (
    "backpack",
    "backpack_dog",
    "berry_bowl",
    "colorful_sneaker",
    "dog",
    "dog2",
    "dog8",
    "pink_sunglasses",
    "rc_car",
    "robot_toy",
    "vase",
    "wolf_plushie",
)

TRAIN_OBJECTS: tuple[str, ...] = (
    "bear_plushie",
    "can",
    "candle",
    "cat",
    "cat2",
    "clock",
    "dog3",
    "dog5",
    "dog6",
    "dog7",
    "duck_toy",
    "fancy_boot",
    "grey_sloth_plushie",
    "monster_toy",
    "poop_emoji",
    "red_cartoon",
    "shiny_sneaker",
    "teapot",
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Pair:
    obj: str
    photo_a: str
    photo_b: str


def _list_photos(obj_dir: str) -> list[str]:
    return sorted(
        f for f in os.listdir(obj_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )


class ViewpointPairDataset:
    """Same-object different-view pair sampler.

    Not a torch.utils.data.Dataset because we sample at the batch level
    (one object per slot, two photos per object) rather than at the
    item level. The training loop calls sample_batch() each step.
    """

    def __init__(
        self,
        references_root: str = REFERENCES_ROOT,
        train_objects: Sequence[str] = TRAIN_OBJECTS,
        image_size: int = 224,
        crop_scale_min: float = 0.6,
        seed: int | None = None,
    ) -> None:
        self.references_root = references_root
        self.train_objects = list(train_objects)
        self.image_size = image_size

        self._rng = random.Random(seed)

        self._photos: dict[str, list[str]] = {}
        for obj in self.train_objects:
            obj_dir = os.path.join(references_root, obj)
            if not os.path.isdir(obj_dir):
                raise FileNotFoundError(f"missing object directory: {obj_dir}")
            photos = _list_photos(obj_dir)
            if len(photos) < 2:
                raise ValueError(f"object {obj!r} has <2 photos; cannot pair")
            self._photos[obj] = photos

        self._pairs: list[Pair] = [
            Pair(obj, a, b)
            for obj, photos in self._photos.items()
            for a, b in combinations(photos, 2)
        ]

        self._transform = transforms.Compose([
            transforms.RandomResizedCrop(
                image_size,
                scale=(crop_scale_min, 1.0),
                ratio=(0.9, 1.1),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self._pairs)

    @property
    def num_objects(self) -> int:
        return len(self.train_objects)

    @property
    def num_photos(self) -> int:
        return sum(len(v) for v in self._photos.values())

    def _load_and_augment(self, obj: str, fname: str) -> torch.Tensor:
        path = os.path.join(self.references_root, obj, fname)
        img = Image.open(path).convert("RGB")
        return self._transform(img)

    def sample_batch(self, k: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample k same-object pairs, one pair per object (no replacement).

        Returns (clean, paired), each shape (k, 3, H, W). Each image is
        independently augmented (crop + flip) so the two views of the
        same object differ both in source viewpoint and in augmentation.
        """
        if k > len(self.train_objects):
            raise ValueError(
                f"batch size {k} exceeds train objects {len(self.train_objects)}; "
                "would force object-level repetition."
            )
        objs = self._rng.sample(self.train_objects, k)
        clean_imgs: list[torch.Tensor] = []
        paired_imgs: list[torch.Tensor] = []
        for obj in objs:
            a, b = self._rng.sample(self._photos[obj], 2)
            clean_imgs.append(self._load_and_augment(obj, a))
            paired_imgs.append(self._load_and_augment(obj, b))
        return torch.stack(clean_imgs, 0), torch.stack(paired_imgs, 0)
