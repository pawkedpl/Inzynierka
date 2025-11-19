"""
Trening klasyfikatora zmian skórnych (benign vs malignant) — wersja 4
- opcjonalny AUTO-CROP czarnych/białych marginesów (dermatoskop, białe tło)
- bez OpenCV (PIL + NumPy), Windows-friendly
- bezpieczny split po pacjentach (fallback bez grup, gdy grup zbyt mało)

Użycie (przykład):
python train.py ^
  --benign-dir ".\\melanoma_cancer_dataset\\benign" ^
  --malignant-dir ".\\melanoma_cancer_dataset\\malignant" ^
  --csv ".\\data\\labels_10k.csv" ^
  --epochs 10 --img-size 512 --batch-size 16 ^
  --outdir ".\\checkpoints_10k_crop" ^
  --grouping filename --balance --autocrop
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import re
import json
import hashlib
import warnings

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

# ------------------------
# Konfiguracja losowości
# ------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ------------------------
# Utilities
# ------------------------

def log(msg: str):
    print(f"[train] {msg}")


def build_csv_from_folders(
    root: str | Path = ".",
    benign_dir: str | Path = "benign",
    malignant_dir: str | Path = "malignant",
    out_csv: str | Path = "data/labels.csv",
) -> Path:
    """Buduje CSV: filepath,label,patient_id na podstawie dwóch folderów."""
    root = Path(root)
    bdir = (root / benign_dir).resolve()
    mdir = (root / malignant_dir).resolve()
    assert bdir.exists(), f"Nie znaleziono katalogu benign: {bdir}"
    assert mdir.exists(), f"Nie znaleziono katalogu malignant: {mdir}"

    records = []
    for lbl, d in [(0, bdir), (1, mdir)]:
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                stem = p.stem
                # spróbuj wyciągnąć patient_id z prefiksu pliku; jeśli brak — użyj całej nazwy
                m = re.match(r"([^_]+)_", stem)
                patient_id = m.group(1) if m else stem
                records.append(
                    {"filepath": str(p), "label": int(lbl), "patient_id": patient_id}
                )

    out_path = (root / out_csv).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame.from_records(records)
    if df.empty:
        raise RuntimeError("Nie znaleziono obrazów w podanych folderach.")
    df.to_csv(out_path, index=False)
    log(f"Zapisano CSV: {out_path} (rekordów: {len(df)})")
    return out_path


def ensure_groups(df: pd.DataFrame, mode: str = "auto") -> pd.DataFrame:
    """Zapewnij sensowne `patient_id` do grupowania.
    - 'auto': jeśli unikalnych patient_id < 3 → ustaw identyfikator na bazie ścieżki pliku
    - 'filename': zawsze wymuś patient_id = hash(filepath)
    - 'none': usuń patient_id → split bez grup
    """
    df = df.copy()
    mode = mode.lower()

    def filename_group(path: str) -> str:
        return hashlib.md5(path.encode("utf-8")).hexdigest()[:10]

    if mode == "none":
        if "patient_id" in df.columns:
            df = df.drop(columns=["patient_id"])
        return df

    n_groups = df["patient_id"].astype(str).nunique() if "patient_id" in df.columns else 0
    if mode == "filename" or (mode == "auto" and n_groups < 3):
        df["patient_id"] = df["filepath"].astype(str).apply(filename_group)
        log(f"Ustawiono grouping=filename (unikalne grupy: {df['patient_id'].nunique()})")
        return df

    log(f"Używam istniejących patient_id (unikalne grupy: {n_groups})")
    return df


def simple_splits(df: pd.DataFrame, val_frac: float, test_frac: float):
    """Zwykły shuffle split (bez grup), z gwarancją niepustych zbiorów."""
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n = len(df)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    n_train = max(1, n - n_test - n_val)
    if n_train <= 0:
        n_train = max(1, n - 2)
        n_val = 1
        n_test = 1
    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train : n_train + n_val]
    test_df = df.iloc[n_train + n_val :]
    if len(test_df) == 0:
        test_df = val_df.sample(n=1, random_state=SEED)
        val_df = val_df.drop(test_df.index)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def grouped_splits(df: pd.DataFrame, val_frac: float, test_frac: float):
    """Podział po pacjentach (GroupShuffleSplit). Jeśli grup < 3 → fallback."""
    if "patient_id" not in df.columns:
        log("Brak patient_id → zwykły shuffle split (bez grup).")
        return simple_splits(df, val_frac, test_frac)

    groups = df["patient_id"].astype(str).values
    n_groups = len(np.unique(groups))
    log(f"Liczba unikalnych grup (patient_id): {n_groups}")
    if n_groups < 3:
        log("Za mało grup do GroupShuffleSplit → fallback na zwykły split.")
        return simple_splits(df.drop(columns=["patient_id"]), val_frac, test_frac)

    gss_test = GroupShuffleSplit(n_splits=1, test_size=max(min(test_frac, 0.4), 0.05), random_state=SEED)
    idx_trainval, idx_test = next(gss_test.split(df, groups=groups))
    df_trainval = df.iloc[idx_trainval].reset_index(drop=True)
    df_test = df.iloc[idx_test].reset_index(drop=True)

    groups_tv = df_trainval["patient_id"].astype(str).values
    val_rel = val_frac / max(1e-8 + (1 - test_frac), 1e-8)
    val_rel = float(np.clip(val_rel, 0.05, 0.4))
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_rel, random_state=SEED)
    idx_train, idx_val = next(gss_val.split(df_trainval, groups=groups_tv))

    train_df = df_trainval.iloc[idx_train].reset_index(drop=True)
    val_df = df_trainval.iloc[idx_val].reset_index(drop=True)

    if len(val_df) == 0:
        val_df = train_df.sample(n=1, random_state=SEED)
        train_df = train_df.drop(val_df.index).reset_index(drop=True)
    if len(df_test) == 0:
        df_test = train_df.sample(n=1, random_state=SEED)
        train_df = train_df.drop(df_test.index).reset_index(drop=True)

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), df_test.reset_index(drop=True)


# ------------------------
# Pre-processing: AUTO CROP
# ------------------------

class AutoCropBlackWhite:
    """
    Proste przycinanie do treści: usuwa grube czarne/białe marginesy (np. okrąg dermatoskopu).
    - bez OpenCV (PIL + NumPy)
    - zachowuje delikatny 'padding' wokół kadru
    """
    def __init__(self, pad_ratio: float = 0.02, min_keep: float = 0.3):
        """
        pad_ratio: ile marginesu zostawić po cropie (procent wysokości/szerokości)
        min_keep: jeżeli wykryty obszar treści < min_keep * area obrazu → zrezygnuj z croppingu
        """
        self.pad_ratio = pad_ratio
        self.min_keep = min_keep

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.asarray(img)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return img

        # jasność (luma)
        y = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.float32)
        # maska "nie tło": odetnij bardzo ciemne i bardzo jasne
        mask = (y > 30) & (y < 245)

        # wspomóż się "nasyceniem" (różnice kanałów) — włosy/marker też zostają jako treść
        sat = arr.max(axis=2) - arr.min(axis=2)
        mask |= sat > 12

        coords = np.argwhere(mask)
        if coords.size == 0:
            return img

        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        h, w = arr.shape[:2]

        if (y1 - y0) * (x1 - x0) < self.min_keep * h * w:
            return img

        pad_y = int(self.pad_ratio * h)
        pad_x = int(self.pad_ratio * w)
        y0 = max(0, y0 - pad_y)
        y1 = min(h, y1 + pad_y)
        x0 = max(0, x0 - pad_x)
        x1 = min(w, x1 + pad_x)

        cropped = arr[y0:y1, x0:x1]
        return Image.fromarray(cropped)


# ------------------------
# Dataset / Model
# ------------------------

class SkinDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, img_size: int = 512, aug: bool = False,
                 autocrop: bool = False, crop_pad: float = 0.02, crop_min_keep: float = 0.3):
        self.frame = frame.reset_index(drop=True)
        self.aug = aug
        self.size = img_size
        self.pre = AutoCropBlackWhite(pad_ratio=crop_pad, min_keep=crop_min_keep) if autocrop else None

        self.t_basic = T.Compose([
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.t_aug = T.Compose([
            T.Resize(int(img_size * 1.1), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.RandomResizedCrop((img_size, img_size), scale=(0.6, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        img = Image.open(row.filepath).convert("RGB")
        if self.pre is not None:
            img = self.pre(img)
        x = self.t_aug(img) if self.aug else self.t_basic(img)
        y = torch.tensor(float(row.label), dtype=torch.float32)
        return x, y


class EffB0(nn.Module):
    def __init__(self):
        super().__init__()
        base = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_feats = base.classifier[1].in_features
        base.classifier[1] = nn.Linear(in_feats, 1)
        self.model = base

    def forward(self, x):
        return self.model(x).squeeze(1)


# ------------------------
# Pętle tren./wal./test + kalibracja
# ------------------------

def epoch_run(net: nn.Module, loader: DataLoader, opt: torch.optim.Optimizer | None, device: str):
    net.train(opt is not None)
    y_true, y_prob = [], []
    losses = []
    iterator = tqdm(loader, desc=("train" if opt is not None else "eval"), ncols=80)
    for x, y in iterator:
        x = x.to(device)
        y = y.to(device)
        logits = net(x)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        losses.append(loss.item())
        iterator.set_postfix(loss=float(loss.item()))
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            y_true.extend(y.detach().cpu().numpy().tolist())
            y_prob.extend(probs.detach().cpu().numpy().tolist())
    if len(y_true) == 0:
        return float("nan"), float("nan"), float("nan")
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    try:
        auroc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auroc = float("nan")
    try:
        brier = brier_score_loss(y_true, y_prob)
    except ValueError:
        brier = float("nan")
    return float(np.mean(losses)), float(auroc), float(brier)


@torch.no_grad()
def collect_logits(net: nn.Module, loader: DataLoader, device: str):
    net.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        x = x.to(device)
        logits = net(x).detach().cpu().numpy()
        all_logits.append(logits)
        all_labels.append(y.numpy())
    if len(all_logits) == 0:
        return np.array([]), np.array([])
    return np.concatenate(all_logits), np.concatenate(all_labels)


@torch.no_grad()
def calibrate_temperature(logits: np.ndarray, labels: np.ndarray):
    if logits.size == 0:
        return 1.0, float("nan")
    labels = labels.astype(np.float64)
    temps = np.linspace(0.5, 3.0, 26)
    best_T, best_brier = 1.0, 1e9
    for T in temps:
        probs = 1.0 / (1.0 + np.exp(-(logits / T)))
        brier = brier_score_loss(labels, probs)
        if brier < best_brier:
            best_brier, best_T = brier, T
    return float(best_T), float(best_brier)


# ------------------------
# Argumenty / main
# ------------------------

@dataclass
class Args:
    csv: str = "data/labels.csv"
    benign_dir: str = "benign"
    malignant_dir: str = "malignant"
    img_size: int = 512
    batch_size: int = 16
    epochs: int = 15
    lr: float = 3e-4
    weight_decay: float = 1e-4
    outdir: str = "checkpoints"
    val_split: float = 0.15
    test_split: float = 0.15
    balance: bool = False
    grouping: str = "auto"   # auto|filename|none
    autocrop: bool = False
    crop_pad: float = 0.02
    crop_min_keep: float = 0.3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/labels.csv")
    p.add_argument("--benign-dir", default="benign")
    p.add_argument("--malignant-dir", default="malignant")
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--outdir", default="checkpoints")
    p.add_argument("--val-split", type=float, default=0.15)
    p.add_argument("--test-split", type=float, default=0.15)
    p.add_argument("--balance", action="store_true")
    p.add_argument("--grouping", default="auto", choices=["auto", "filename", "none"])
    # Auto-crop
    p.add_argument("--autocrop", action="store_true", help="Włącz automatyczne przycinanie czerni/bieli")
    p.add_argument("--crop-pad", type=float, default=0.02, help="Padding po przycięciu (0.0–0.1)")
    p.add_argument("--crop-min-keep", type=float, default=0.3, help="Minimalna część obrazu, by zaakceptować crop")

    a = p.parse_args()

    root = Path(".")
    outdir = (root / a.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    csv_path = root / a.csv
    if not csv_path.exists():
        build_csv_from_folders(root, a.benign_dir, a.malignant_dir, a.csv)
    df = pd.read_csv(csv_path)

    required = {"filepath", "label"}
    assert required.issubset(df.columns), f"CSV musi zawierać kolumny: {required}"
    if "patient_id" not in df.columns:
        df["patient_id"] = "unknown"

    # Grupy
    df = ensure_groups(df, a.grouping)

    # Splity
    train_df, val_df, test_df = grouped_splits(df, a.val_split, a.test_split)

    def stats(name, frame):
        cnt = len(frame)
        cls = frame["label"].value_counts().to_dict()
        groups = frame["patient_id"].nunique() if "patient_id" in frame.columns else "n/a"
        return f"{name}: {cnt}  | klasy: {cls} | grupy: {groups}"

    log(stats("TRAIN", train_df))
    log(stats("VAL", val_df))
    log(stats("TEST", test_df))

    # Datasety / Loadery
    train_ds = SkinDataset(train_df, img_size=a.img_size, aug=True,
                           autocrop=a.autocrop, crop_pad=a.crop_pad, crop_min_keep=a.crop_min_keep)
    val_ds   = SkinDataset(val_df,   img_size=a.img_size, aug=False,
                           autocrop=a.autocrop, crop_pad=a.crop_pad, crop_min_keep=a.crop_min_keep)
    test_ds  = SkinDataset(test_df,  img_size=a.img_size, aug=False,
                           autocrop=a.autocrop, crop_pad=a.crop_pad, crop_min_keep=a.crop_min_keep)

    if a.balance:
        class_counts = train_df["label"].value_counts().to_dict()
        weights = [1.0 / class_counts[int(y)] for y in train_df["label"]]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=a.batch_size, sampler=sampler, num_workers=0)
    else:
        train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=0)

    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=a.batch_size, shuffle=False, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = EffB0().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    best_val_auc = -1.0
    best_path = outdir / "best.pt"

    log(f"Start training: epochs={a.epochs}, batches/train={len(train_ds)//a.batch_size + 1}, batches/val={len(val_ds)//a.batch_size + 1}")
    for epoch in range(1, a.epochs + 1):
        tr_loss, tr_auc, tr_brier = epoch_run(model, train_loader, opt, device)
        va_loss, va_auc, va_brier = epoch_run(model, val_loader, None, device)
        log(f"Epoch {epoch:02d} | train loss {tr_loss:.4f} auc {tr_auc:.3f} | val loss {va_loss:.4f} auc {va_auc:.3f} brier {va_brier:.4f}")
        if np.isfinite(va_auc) and va_auc > best_val_auc:
            best_val_auc = va_auc
            torch.save(model.state_dict(), best_path)
            log(f"  ↳ Zapisano: {best_path}")

    # Test
    model.load_state_dict(torch.load(best_path, map_location=device))
    te_loss, te_auc, te_brier = epoch_run(model, test_loader, None, device)
    log(f"TEST | loss {te_loss:.4f} auc {te_auc:.3f} brier {te_brier:.4f}")

    # Kalibracja temperatury na walidacji
    val_logits, val_labels = collect_logits(model, val_loader, device)
    T_opt, brier_after = calibrate_temperature(val_logits, val_labels)
    (outdir / "temperature.txt").write_text(str(T_opt))
    log(f"Temperatura optymalna: {T_opt:.2f} (Brier={brier_after:.4f}) → {outdir / 'temperature.txt'}")

    # Raport JSON
    report = {
        "val_auc": float(best_val_auc),
        "test_auc": float(te_auc),
        "test_brier": float(te_brier),
        "temperature": float(T_opt),
        "samples": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "autocrop": bool(a.autocrop),
        "crop_pad": float(a.crop_pad),
        "crop_min_keep": float(a.crop_min_keep),
    }
    (outdir / "report.json").write_text(json.dumps(report, indent=2))
    log(f"Zapisano raport: {outdir / 'report.json'}")


if __name__ == "__main__":
    main()
