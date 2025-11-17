import argparse
import json
import math
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import Dataset, DataLoader


# ---------------------------
# 유틸
# ---------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def haversine_m(lat1, lon1, lat2, lon2):
    """
    위경도(degree)를 받아 지표면 거리(m) 계산
    """
    R = 6371000.0  # Earth radius (m)
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


# ---------------------------
# 상수 정의
# ---------------------------

# 입력 feature (연속형)
FEATURES = [
    "longitude",
    "latitude",
    "bearing",
    "signed_turn",
    "euc_speed",
    "time_gap",
    "distance_gap",
    "distanceToShore",
]

# 회귀 타깃: 다음 시점의 위치/속도/해안거리
TARGET_REG = ["latitude", "longitude", "euc_speed", "distanceToShore"]

# 분류 타깃: 다음 시점의 행동 상태
TARGET_CLS = "label"


# ---------------------------
# Dataset
# ---------------------------

class TrajWindowMultiTaskDataset(Dataset):
    """
    sliding window로 (X, y_reg, y_cls) 샘플 생성
    - X      : [k, F]
    - y_reg  : [4]  (lat, lon, speed, distanceToShore)
    - y_cls  : []   (class index)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        ids,
        k: int,
        scaler: StandardScaler,
        label_enc: LabelEncoder,
    ):
        super().__init__()
        self.k = k
        self.scaler = scaler
        self.label_enc = label_enc

        xs = []
        ys_reg = []
        ys_cls = []

        use_df = df[df["id"].isin(ids)].copy()
        # id, t 기준 정렬 보장
        use_df = use_df.sort_values(["id", "t"])

        for gid, g in use_df.groupby("id"):
            arr_feat = g[FEATURES].to_numpy(dtype=np.float32)
            arr_reg = g[TARGET_REG].to_numpy(dtype=np.float32)
            arr_cls = g["label_idx"].to_numpy(dtype=np.int64)

            if len(arr_feat) <= k:
                continue

            arr_feat = self.scaler.transform(arr_feat)

            # sliding window
            for i in range(len(arr_feat) - k):
                xs.append(arr_feat[i : i + k])
                ys_reg.append(arr_reg[i + k])      # 다음 시점
                ys_cls.append(arr_cls[i + k])

        self.X = np.asarray(xs, dtype=np.float32)
        self.y_reg = np.asarray(ys_reg, dtype=np.float32)
        self.y_cls = np.asarray(ys_cls, dtype=np.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx])          # [k, F]
        y_reg = torch.from_numpy(self.y_reg[idx])  # [4]
        y_cls = torch.tensor(self.y_cls[idx])      # []
        return x, y_reg, y_cls


# ---------------------------
# 데이터 로드 & split
# ---------------------------

def load_and_prepare(csv_path: Path, seed: int = 42):
    df = pd.read_csv(csv_path)

    required_cols = {
        "id",
        "t",
        "longitude",
        "latitude",
        "bearing",
        "signed_turn",
        "euc_speed",
        "time_gap",
        "distance_gap",
        "distanceToShore",
        "label",
    }
    assert required_cols.issubset(df.columns), f"CSV에 필요한 컬럼이 없습니다: {required_cols - set(df.columns)}"

    # 시간 처리 및 정렬
    df["t"] = pd.to_datetime(df["t"], utc=True, errors="coerce")
    df = df.dropna(subset=["t", "latitude", "longitude"])
    df = df.sort_values(["id", "t"])

    # 위경도 sanity check
    df = df[
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    ].copy()

    # label 인코딩
    label_enc = LabelEncoder()
    df["label_idx"] = label_enc.fit_transform(df["label"].astype(str))

    # id 단위 split
    rng = random.Random(seed)
    ids = df["id"].drop_duplicates().tolist()
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    splits = {
        "train": ids[:n_train],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }

    return df, splits, label_enc


# ---------------------------
# 모델 정의
# ---------------------------

class LSTMPolicyMultiTask(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden: int = 256,
        layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)

        # 회귀 head (lat, lon, speed, distanceToShore)
        self.head_reg = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 4),
        )
        # 분류 head (label)
        self.head_cls = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        # x: [B, T, F]
        _, (h_n, _) = self.lstm(x)
        h = h_n[-1]  # [B, H]
        h = self.dropout(h)
        y_reg = self.head_reg(h)   # [B, 4]
        logits = self.head_cls(h)  # [B, C]
        return y_reg, logits


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: [B, T, D]
        T = x.size(1)
        return x + self.pe[:, :T, :]


class TransformerPolicyMultiTask(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 3,
        dim_ff: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.inp = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.head_reg = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 4),
        )
        self.head_cls = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        # x: [B, T, F]
        z = self.inp(x)
        z = self.pos(z)
        z = self.encoder(z)
        h = z[:, -1]  # 마지막 토큰의 representation
        y_reg = self.head_reg(h)
        logits = self.head_cls(h)
        return y_reg, logits


# ---------------------------
# 학습 / 평가 루프
# ---------------------------

def train_one_epoch(
    model,
    loader,
    opt,
    device,
    w_pos: float,
    w_speed: float,
    w_d2s: float,
    w_label: float,
):
    model.train()
    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss()

    total_loss = 0.0

    for X, y_reg, y_cls in loader:
        X = X.to(device)
        y_reg = y_reg.to(device)  # [B, 4]
        y_cls = y_cls.to(device)  # [B]

        opt.zero_grad()
        pred_reg, logits = model(X)

        # 회귀 loss 쪼개기
        # y_reg: [lat, lon, speed, d2s]
        loss_pos = mse(pred_reg[:, 0:2], y_reg[:, 0:2])
        loss_speed = mse(pred_reg[:, 2], y_reg[:, 2])
        loss_d2s = mse(pred_reg[:, 3], y_reg[:, 3])
        loss_label = ce(logits, y_cls)

        loss = (
            w_pos * loss_pos
            + w_speed * loss_speed
            + w_d2s * loss_d2s
            + w_label * loss_label
        )

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        total_loss += loss.item() * X.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_metrics(model, loader, device):
    model.eval()
    mse = nn.MSELoss(reduction="sum")

    total_pos_mse = 0.0
    total_speed_mae = 0.0
    total_d2s_mae = 0.0
    total = 0

    correct = 0

    all_true_pos = []
    all_pred_pos = []

    for X, y_reg, y_cls in loader:
        X = X.to(device)
        y_reg = y_reg.to(device)
        y_cls = y_cls.to(device)

        pred_reg, logits = model(X)

        # 위치 MSE (degree^2)
        total_pos_mse += mse(
            pred_reg[:, 0:2], y_reg[:, 0:2]
        ).item()

        # speed, d2s MAE
        total_speed_mae += torch.abs(
            pred_reg[:, 2] - y_reg[:, 2]
        ).sum().item()
        total_d2s_mae += torch.abs(
            pred_reg[:, 3] - y_reg[:, 3]
        ).sum().item()

        # label accuracy
        pred_cls = logits.argmax(dim=1)
        correct += (pred_cls == y_cls).sum().item()

        # ADE 계산용
        all_true_pos.append(y_reg[:, 0:2].cpu().numpy())
        all_pred_pos.append(pred_reg[:, 0:2].cpu().numpy())

        total += X.size(0)

    y_true_pos = np.concatenate(all_true_pos, axis=0)
    y_pred_pos = np.concatenate(all_pred_pos, axis=0)

    ade_m = haversine_m(
        y_true_pos[:, 0],
        y_true_pos[:, 1],
        y_pred_pos[:, 0],
        y_pred_pos[:, 1],
    ).mean()

    metrics = {
        "pos_MSE_deg2": total_pos_mse / total,
        "ADE_m": float(ade_m),
        "speed_MAE": total_speed_mae / total,
        "d2s_MAE": total_d2s_mae / total,
        "label_acc": correct / total,
    }
    return metrics


# ---------------------------
# main
# ---------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--outdir", type=str, required=True)
    parser.add_argument("--model", type=str, choices=["lstm", "transformer"], default="lstm")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)

    # LSTM 하이퍼파라미터
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Transformer 하이퍼파라미터
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dim-ff", type=int, default=1024)

    # 다중 목적 함수 가중치
    parser.add_argument("--w-pos", type=float, default=1.0)
    parser.add_argument("--w-speed", type=float, default=0.3)
    parser.add_argument("--w-d2s", type=float, default=0.3)
    parser.add_argument("--w-label", type=float, default=1.0)

    args = parser.parse_args()

    set_seed(args.seed)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 데이터 로드
    df, splits, label_enc = load_and_prepare(Path(args.csv), seed=args.seed)
    num_classes = len(label_enc.classes_)
    print(f"Number of classes in label: {num_classes}")

    # scaler는 train id만으로 fit
    scaler = StandardScaler()
    scaler.fit(df[df["id"].isin(splits["train"])][FEATURES].values)

    joblib.dump(scaler, outdir / "scaler.pkl")
    joblib.dump(label_enc, outdir / "label_encoder.pkl")

    # Dataset & DataLoader
    ds_train = TrajWindowMultiTaskDataset(
        df, splits["train"], k=args.k, scaler=scaler, label_enc=label_enc
    )
    ds_val = TrajWindowMultiTaskDataset(
        df, splits["val"], k=args.k, scaler=scaler, label_enc=label_enc
    )
    ds_test = TrajWindowMultiTaskDataset(
        df, splits["test"], k=args.k, scaler=scaler, label_enc=label_enc
    )

    print(
        f"Train: {len(ds_train)} samples, Val: {len(ds_val)} samples, Test: {len(ds_test)} samples"
    )

    dl_train = DataLoader(
        ds_train,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    dl_test = DataLoader(
        ds_test,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    input_dim = len(FEATURES)

    # 모델 생성
    if args.model == "lstm":
        model = LSTMPolicyMultiTask(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden=args.hidden,
            layers=args.layers,
            dropout=args.dropout,
        )
    else:
        model = TransformerPolicyMultiTask(
            input_dim=input_dim,
            num_classes=num_classes,
            d_model=args.d-model if hasattr(args, "d-model") else args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dim_ff=args.dim_ff,
            dropout=args.dropout,
        )

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val_ade = float("inf")
    best_path = outdir / f"best_{args.model}_multitask.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(
            model,
            dl_train,
            opt,
            device,
            args.w_pos,
            args.w_speed,
            args.w_d2s,
            args.w_label,
        )
        val_metrics = eval_metrics(model, dl_val, device)

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={tr_loss:.4f} | "
            f"val_ADE={val_metrics['ADE_m']:.3f}m | "
            f"val_posMSE={val_metrics['pos_MSE_deg2']:.5f} | "
            f"val_speedMAE={val_metrics['speed_MAE']:.4f} | "
            f"val_d2sMAE={val_metrics['d2s_MAE']:.1f} | "
            f"val_acc={val_metrics['label_acc']*100:.1f}%"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
        )

        # best 모델은 여전히 ADE(m)를 기준으로 선정
        if val_metrics["ADE_m"] < best_val_ade:
            best_val_ade = val_metrics["ADE_m"]
            torch.save(model.state_dict(), best_path)

    # best 모델 로드 후 test 평가
    print(f"Loading best model from {best_path}")
    model.load_state_dict(torch.load(best_path, map_location=device))
    test_metrics = eval_metrics(model, dl_test, device)
    print("Test metrics:", test_metrics)

    # 결과 저장
    results_path = outdir / "results_multitask.json"
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {}

    results[args.model] = {
        "best_val_ADE_m": best_val_ade,
        "test_metrics": test_metrics,
        "features": FEATURES,
        "target_reg": TARGET_REG,
        "target_cls": TARGET_CLS,
        "loss_weights": {
            "w_pos": args.w_pos,
            "w_speed": args.w_speed,
            "w_d2s": args.w_d2s,
            "w_label": args.w_label,
        },
        "history": history,
    }

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
