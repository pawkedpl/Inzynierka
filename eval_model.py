# -*- coding: utf-8 -*-
"""
Ewaluacja wytrenowanego modelu (bez autocropa).
- Odtwarza split jak w train.py (ten sam SEED i grouping).
- Liczy metryki i confusion matrix na TEŚCIE.
- Dobiera próg na walidacji (maks. F1 lub Youden J), ale podaje też wyniki dla progu 0.5.
- Zapisuje:
    outdir/predictions_test.csv
    outdir/eval_report.json
    (opcjonalnie) outdir/roc_curve.png, outdir/pr_curve.png
Użycie (przykład z Twoimi katalogami 10k bez autocropa):
    python eval_model.py ^
      --benign-dir ".\\melanoma_cancer_dataset\\benign" ^
      --malignant-dir ".\\melanoma_cancer_dataset\\malignant" ^
      --csv ".\\data\\labels_10k.csv" ^
      --checkpoint ".\\checkpoints_10k\\best.pt" ^
      --temperature ".\\checkpoints_10k\\temperature.txt" ^
      --outdir ".\\eval_10k"
"""
from __future__ import annotations

import argparse, json, re, hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix, precision_recall_curve, roc_curve, f1_score
)
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------- utils ----------
def log(msg: str): print(f"[eval] {msg}")

def read_temperature(path: Path) -> float:
    if path and path.exists():
        try:
            return float(path.read_text().strip())
        except Exception:
            pass
    return 1.0

def build_csv_from_folders(root: Path, benign_dir: str | Path, malignant_dir: str | Path, out_csv: str | Path) -> Path:
    root = Path(root)
    bdir = (root / benign_dir).resolve()
    mdir = (root / malignant_dir).resolve()
    assert bdir.exists(), f"Nie znaleziono katalogu benign: {bdir}"
    assert mdir.exists(), f"Nie znaleziono katalogu malignant: {mdir}"
    records=[]
    for lbl, d in [(0, bdir), (1, mdir)]:
        for p in sorted(d.rglob('*')):
            if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}:
                stem = p.stem
                m = re.match(r'([^_]+)_', stem)
                patient_id = m.group(1) if m else stem
                records.append({'filepath': str(p), 'label': int(lbl), 'patient_id': patient_id})
    out_path = (root / out_csv).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame.from_records(records)
    if df.empty: raise RuntimeError("Brak obrazów.")
    df.to_csv(out_path, index=False)
    log(f"Zapisano CSV: {out_path} (rekordów: {len(df)})")
    return out_path

def ensure_groups(df: pd.DataFrame, mode: str='auto') -> pd.DataFrame:
    df = df.copy()
    mode = mode.lower()
    def filename_group(path: str) -> str:
        return hashlib.md5(path.encode('utf-8')).hexdigest()[:10]
    if 'patient_id' not in df.columns:
        df['patient_id'] = 'unknown'
    n_groups = df['patient_id'].astype(str).nunique()
    if mode == 'filename' or (mode=='auto' and n_groups < 3):
        df['patient_id'] = df['filepath'].astype(str).apply(filename_group)
        log(f"Ustawiono grouping=filename (unikalne grupy: {df['patient_id'].nunique()})")
    else:
        log(f"Używam istniejących patient_id (unikalne grupy: {n_groups})")
    return df

def grouped_splits(df: pd.DataFrame, val_frac: float, test_frac: float):
    groups = df['patient_id'].astype(str).values
    gss_test = GroupShuffleSplit(n_splits=1, test_size=max(min(test_frac,0.4),0.05), random_state=SEED)
    idx_trainval, idx_test = next(gss_test.split(df, groups=groups))
    df_tv = df.iloc[idx_trainval].reset_index(drop=True)
    df_te = df.iloc[idx_test].reset_index(drop=True)
    groups_tv = df_tv['patient_id'].astype(str).values
    val_rel = float(np.clip(val_frac / max(1e-8 + (1 - test_frac), 1e-8), 0.05, 0.4))
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_rel, random_state=SEED)
    idx_train, idx_val = next(gss_val.split(df_tv, groups=groups_tv))
    df_tr = df_tv.iloc[idx_train].reset_index(drop=True)
    df_va = df_tv.iloc[idx_val].reset_index(drop=True)
    return df_tr, df_va, df_te

# ---------- data ----------
class SkinDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, img_size: int = 512):
        self.frame = frame.reset_index(drop=True)
        self.t = T.Compose([
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])
    def __len__(self): return len(self.frame)
    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        img = Image.open(row.filepath).convert("RGB")
        x = self.t(img)
        y = float(row.label)
        return x, y, row.filepath

# ---------- model ----------
class EffB0(nn.Module):
    def __init__(self):
        super().__init__()
        base = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_feats = base.classifier[1].in_features
        base.classifier[1] = nn.Linear(in_feats, 1)
        self.model = base
    def forward(self, x):
        return self.model(x).squeeze(1)

# ---------- metrics ----------
def summarize_at_threshold(y_true, y_prob, thr: float):
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    acc = (tp+tn)/max(len(y_true),1)
    prec = tp / max(tp+fp, 1)
    rec = tp / max(tp+fn, 1)
    spec = tn / max(tn+fp, 1)
    f1 = f1_score(y_true, y_pred) if (tp+fp>0 and tp+fn>0) else 0.0
    return dict(threshold=thr, tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
                accuracy=float(acc), precision=float(prec), recall=float(rec),
                specificity=float(spec), f1=float(f1))

def pick_threshold_val(y_true, y_prob, mode: str="f1"):
    # wybór progu na walidacji
    precisions, recalls, ths = precision_recall_curve(y_true, y_prob)
    best_thr = 0.5
    best_val = -1
    for thr in np.linspace(0.05,0.95,181):
        y_pred = (y_prob >= thr).astype(int)
        if mode=="youden":
            # Youden J = TPR + TNR - 1
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
            tpr = tp / max(tp+fn,1); tnr = tn / max(tn+fp,1)
            val = tpr + tnr - 1
        else:
            val = f1_score(y_true, y_pred) if (y_pred.sum()>0) else -1
        if val > best_val:
            best_val, best_thr = val, thr
    return float(best_thr)

# ---------- plotting (optional) ----------
def try_plot_curves(y_true, y_prob, outdir: Path):
    try:
        import matplotlib.pyplot as plt
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = roc_auc_score(y_true, y_prob)
        plt.figure()
        plt.plot(fpr, tpr, lw=2, label=f"ROC AUC={roc_auc:.3f}")
        plt.plot([0,1],[0,1],"--",lw=1)
        plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(); plt.tight_layout()
        plt.savefig(outdir / "roc_curve.png", dpi=160); plt.close()

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        plt.figure()
        plt.plot(rec, prec, lw=2, label=f"AP={ap:.3f}")
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(); plt.tight_layout()
        plt.savefig(outdir / "pr_curve.png", dpi=160); plt.close()
    except Exception as e:
        log(f"Pomijam wykresy (problem z matplotlib?): {e}")

# ---------- main ----------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/labels.csv")
    p.add_argument("--benign-dir", default="benign")
    p.add_argument("--malignant-dir", default="malignant")
    p.add_argument("--grouping", default="filename", choices=["auto","filename","none"])
    p.add_argument("--val-split", type=float, default=0.15)
    p.add_argument("--test-split", type=float, default=0.15)
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--temperature", default=None)
    p.add_argument("--outdir", default="eval_out")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--thr-mode", default="f1", choices=["f1","youden"])  # wybór progu na wal
    a = p.parse_args()

    root = Path(".")
    outdir = (root / a.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    csv_path = root / a.csv
    if not csv_path.exists():
        csv_path = build_csv_from_folders(root, a.benign_dir, a.malignant_dir, a.csv)
    df = pd.read_csv(csv_path)
    assert {"filepath","label"}.issubset(df.columns), "CSV musi mieć kolumny: filepath,label"
    df = ensure_groups(df, a.grouping)

    train_df, val_df, test_df = grouped_splits(df, a.val_split, a.test_split)
    log(f"Split → train {len(train_df)}, val {len(val_df)}, test {len(test_df)}")

    # dane (bez augmentacji)
    val_loader  = DataLoader(SkinDataset(val_df,  a.img_size), batch_size=a.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(SkinDataset(test_df, a.img_size), batch_size=a.batch_size, shuffle=False, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = EffB0().to(device)
    state = torch.load(a.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    Tcal = read_temperature(Path(a.temperature)) if a.temperature else 1.0
    log(f"Używam temperatury: {Tcal:.2f}")

    @torch.no_grad()
    def infer(loader: DataLoader):
        probs, labels, paths = [], [], []
        for x, y, fp in loader:
            x = x.to(device)
            logits = model(x) / Tcal
            p = torch.sigmoid(logits).cpu().numpy()
            probs.append(p); labels.append(y.numpy()); paths += list(fp)
        if not probs:
            return np.array([]), np.array([]), []
        return np.concatenate(probs), np.concatenate(labels), paths

    # walidacja -> wybór progu
    val_prob, val_y, _ = infer(val_loader)
    thr_best = pick_threshold_val(val_y.astype(int), val_prob.astype(float), mode=a.thr_mode)
    log(f"Wybrany próg ({a.thr_mode}) na walidacji: {thr_best:.3f}")

    # test -> metryki
    te_prob, te_y, te_paths = infer(test_loader)
    y_true = te_y.astype(int)
    y_prob = te_prob.astype(float)

    # podstawowe metryki ciągłe
    auc_roc = float(roc_auc_score(y_true, y_prob))
    ap = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))

    # confusion matrix @ 0.5 i @ thr_best
    stat_05   = summarize_at_threshold(y_true, y_prob, 0.5)
    stat_best = summarize_at_threshold(y_true, y_prob, thr_best)

    # zapisy
    pd.DataFrame({"filepath": te_paths, "label": y_true, "prob": y_prob}).to_csv(outdir / "predictions_test.csv", index=False)

    report = {
        "thresholds": {
            "fixed_0.5": stat_05,
            "best_on_val": stat_best
        },
        "metrics_continuous": {
            "roc_auc": auc_roc,
            "pr_auc": ap,
            "brier": brier
        },
        "sizes": {
            "val": int(len(val_df)),
            "test": int(len(test_df))
        },
        "used_temperature": float(Tcal),
        "checkpoint": str(Path(a.checkpoint).resolve())
    }
    (outdir / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    log(f"Zapisano: {outdir / 'predictions_test.csv'}")
    log(f"Zapisano: {outdir / 'eval_report.json'}")

    if not a.no_plots:
        try_plot_curves(y_true, y_prob, outdir)
        log("Zapisano wykresy: roc_curve.png, pr_curve.png")

    # krótkie podsumowanie na stdout
    log(f"AUC-ROC={auc_roc:.3f}, PR-AUC={ap:.3f}, Brier={brier:.4f}")
    log(f"@0.5  -> TP {stat_05['tp']} FP {stat_05['fp']} TN {stat_05['tn']} FN {stat_05['fn']}, "
        f"Prec {stat_05['precision']:.3f}, Rec {stat_05['recall']:.3f}, F1 {stat_05['f1']:.3f}")
    log(f"@best -> TP {stat_best['tp']} FP {stat_best['fp']} TN {stat_best['tn']} FN {stat_best['fn']}, "
        f"Prec {stat_best['precision']:.3f}, Rec {stat_best['recall']:.3f}, F1 {stat_best['f1']:.3f}")

if __name__ == "__main__":
    main()
