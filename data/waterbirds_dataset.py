"""
PyTorch Dataset for the Waterbirds benchmark (Sagawa et al., 2020 — "Distributionally
Robust Neural Networks for Group Shifts").

Expects the standard `waterbirds_complete95_forest2water2` release layout:

    waterbirds/
        metadata.csv
        001.Black_footed_Albatross/
            Black_Footed_Albatross_0001_796111.jpg
            ...
        ...

metadata.csv columns (as released): img_filename, y, split, place, place_filename
    y      — 0 = landbird, 1 = waterbird
    place  — 0 = land background, 1 = water background
    split  — 0 = train, 1 = val, 2 = test

We define four "groups" as the (y, place) combination. The majority groups
(landbird/land, waterbird/water) are ~95% of training data; the minority
groups (landbird/water, waterbird/land) are the spurious-correlation traps —
worst-group accuracy is dominated by these two.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

SPLIT_MAP = {"train": 0, "val": 1, "test": 2}
N_GROUPS = 4  # (y, place) in {0,1} x {0,1}


def group_id(y: int, place: int) -> int:
    """Maps (label, background) -> a single group index 0..3, matching the
    convention used throughout Group-DRO-style literature: group = y * 2 + place.
    """
    return int(y) * 2 + int(place)


def group_name(g: int) -> str:
    y, place = divmod(g, 2)
    label = "waterbird" if y == 1 else "landbird"
    bg = "on water" if place == 1 else "on land"
    return f"{label} {bg}"


@dataclass
class WaterbirdsSample:
    image_path: str
    y: int
    place: int
    group: int


class WaterbirdsDataset(Dataset):
    def __init__(self, root_dir: str, split: str = "train", transform=None):
        assert split in SPLIT_MAP, f"split must be one of {list(SPLIT_MAP)}"
        self.root_dir = root_dir
        self.transform = transform

        metadata_path = os.path.join(root_dir, "metadata.csv")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                f"Could not find {metadata_path}. Run data/download_waterbirds.sh first "
                "(see its docstring for the dataset URL)."
            )
        df = pd.read_csv(metadata_path)
        df = df[df["split"] == SPLIT_MAP[split]].reset_index(drop=True)
        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.root_dir, row["img_filename"])
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        y = int(row["y"])
        place = int(row["place"])
        g = group_id(y, place)
        return image, y, g

    def group_counts(self) -> dict[int, int]:
        counts = {g: 0 for g in range(N_GROUPS)}
        for _, row in self.df.iterrows():
            counts[group_id(int(row["y"]), int(row["place"]))] += 1
        return counts
