from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .augment import get_eval_transforms, get_train_transforms


class FurnitureDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_root: Path, label_to_idx: dict, transform=None):
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.data_root / row["rel"]
        img = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        label_idx = self.label_to_idx[row["label"]]
        return img, label_idx


def create_dataloaders(
    metadata_csv: Path = Path("data/output/metadata_split.csv"),
    data_root: Path = Path("data"),
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 0,
):
    df = pd.read_csv(metadata_csv)
    df = df[df["split"].isin(["train", "val", "test"])].copy()

    labels = sorted(df["label"].unique())
    label_to_idx = {label: i for i, label in enumerate(labels)}

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    train_ds = FurnitureDataset(
        train_df, data_root, label_to_idx, transform=get_train_transforms(image_size)
    )
    val_ds = FurnitureDataset(
        val_df, data_root, label_to_idx, transform=get_eval_transforms(image_size)
    )
    test_ds = FurnitureDataset(
        test_df, data_root, label_to_idx, transform=get_eval_transforms(image_size)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, label_to_idx