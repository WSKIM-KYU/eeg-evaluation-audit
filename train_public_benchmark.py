r"""
공개 EEG 벤치마크 데이터셋(PhysioNet, BCI Competition IV-2a 등) 검증 스크립트
====================================================================
자체 BDF 파싱 대신, 이미 준비된 X.npy(에포크, 채널, 타임스텝) / y.npy(라벨) 파일을
입력받아 동일한 4개 모델(EEGNet/ShallowConvNet/DeepConvNet/EEG-Conformer)로 학습·평가한다.

사용법:
    python train_public_benchmark.py --x "X_PhysioNet_50.npy" --y "y_PhysioNet_50.npy" ^
        --dataset_name PhysioNet --fs 160 --ablation

    # 피험자 ID가 있는 경우 (피험자 단위 분할 - 강력 권장):
    python train_public_benchmark.py --x X.npy --y y.npy --subject_ids subj.npy ^
        --dataset_name BCI_IV_2a --fs 250 --ablation

주의:
    --subject_ids 를 지정하지 않으면 무작위(랜덤) 트라이얼 분할을 사용한다.
    이 경우 같은 피험자의 에포크가 train/test에 동시에 들어갈 수 있어
    (데이터 누수), 보고되는 정확도가 실제 일반화 성능보다 낙관적으로 나올 수 있다.
    가능하면 반드시 피험자 ID를 함께 제공할 것.

출력 (현재 작업 디렉토리):
    results_table_<dataset_name>.csv
    confusion_matrix_<dataset_name>.csv
    classification_report_<dataset_name>.txt
    ablation_<dataset_name>.csv          (--ablation 지정 시)
    train_log_<dataset_name>.txt
"""

import os
import argparse
import numpy as np
from scipy.signal import butter, filtfilt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def log(msg, log_lines):
    print(msg)
    log_lines.append(msg)


# ==========================================================================
# 전처리
# ==========================================================================
def bandpass_filter(data, low=4.0, high=40.0, fs=250.0, order=5):
    """data: (n_channels, n_samples)"""
    nyq = fs / 2.0
    high = min(high, nyq * 0.98)  # fs가 낮은 데이터셋(예: PhysioNet 160Hz)에서 40Hz가
                                   # Nyquist(80Hz)를 넘지 않도록 안전장치
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    out = np.zeros_like(data)
    for c in range(data.shape[0]):
        out[c] = filtfilt(b, a, data[c])
    return out


def preprocess_epochs(X, fs, apply_filter=True):
    """X: (n_epochs, n_channels, n_samples) -> 필터링 + 에포크별 채널 Z-score 정규화"""
    out = np.zeros_like(X, dtype=np.float32)
    for i in range(X.shape[0]):
        epoch = X[i]
        if apply_filter:
            epoch = bandpass_filter(epoch, fs=fs)
        mean = epoch.mean(axis=1, keepdims=True)
        std = epoch.std(axis=1, keepdims=True) + 1e-8
        out[i] = (epoch - mean) / std
    return out


def make_split(y, subject_ids, test_frac=0.2, seed=SEED):
    if subject_ids is not None:
        unique_subj = np.unique(subject_ids)
        train_subj, test_subj = train_test_split(unique_subj, test_size=test_frac, random_state=seed)
        train_idx = np.isin(subject_ids, train_subj)
        test_idx = np.isin(subject_ids, test_subj)
        mode = "subject-wise"
    else:
        idx = np.arange(len(y))
        train_idx_arr, test_idx_arr = train_test_split(idx, test_size=test_frac, random_state=seed, stratify=y)
        train_idx = np.zeros(len(y), dtype=bool); train_idx[train_idx_arr] = True
        test_idx = np.zeros(len(y), dtype=bool); test_idx[test_idx_arr] = True
        mode = "random-trial (⚠ 피험자 ID 없음 - 데이터 누수 가능)"
    return train_idx, test_idx, mode


# ==========================================================================
# 모델 (train_eeg_conformer.py와 동일한 정의, classifier는 __init__에서 즉시 생성)
# ==========================================================================
def _flatten_dim(feature_extractor, chans, samples):
    with torch.no_grad():
        dummy = torch.zeros(1, 1, chans, samples)
        out = feature_extractor(dummy)
        return int(np.prod(out.shape[1:]))


class EEGNet(nn.Module):
    def __init__(self, n_classes, chans, samples):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, (1, 64), padding=(0, 32), bias=False), nn.BatchNorm2d(16),
            nn.Conv2d(16, 32, (chans, 1), groups=16, bias=False), nn.BatchNorm2d(32),
            nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(0.5),
            nn.Conv2d(32, 32, (1, 16), padding=(0, 8), groups=32, bias=False), nn.BatchNorm2d(32),
            nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(0.5),
        )
        self.classifier = nn.Linear(_flatten_dim(self.features, chans, samples), n_classes)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.view(x.size(0), -1))


class ShallowConvNet(nn.Module):
    def __init__(self, n_classes, chans, samples):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, 40, (1, 25)), nn.Conv2d(40, 40, (chans, 1), bias=False), nn.BatchNorm2d(40))
        self.pool = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.classifier = nn.Linear(_flatten_dim(lambda x: self.pool(torch.square(self.conv(x))), chans, samples), n_classes)

    def forward(self, x):
        x = self.pool(torch.square(self.conv(x)))
        x = torch.log(torch.clamp(x, min=1e-6))
        return self.classifier(x.view(x.size(0), -1))


class DeepConvNet(nn.Module):
    def __init__(self, n_classes, chans, samples):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 25, (1, 10)), nn.Conv2d(25, 25, (chans, 1)), nn.BatchNorm2d(25), nn.ELU(), nn.MaxPool2d((1, 3)),
            nn.Conv2d(25, 50, (1, 10)), nn.BatchNorm2d(50), nn.ELU(), nn.MaxPool2d((1, 3)),
            nn.Conv2d(50, 100, (1, 10)), nn.BatchNorm2d(100), nn.ELU(), nn.MaxPool2d((1, 3)),
        )
        self.classifier = nn.Linear(_flatten_dim(self.features, chans, samples), n_classes)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.view(x.size(0), -1))


class EEGConformer(nn.Module):
    def __init__(self, n_classes, chans, samples, use_transformer=True, d_model=40, nhead=4, num_layers=1):
        super().__init__()
        self.use_transformer = use_transformer
        self.cnn = nn.Sequential(
            nn.Conv2d(1, d_model, (1, 25), padding=(0, 12), bias=False),
            nn.Conv2d(d_model, d_model, (chans, 1), bias=False),
            nn.BatchNorm2d(d_model), nn.ELU(),
            nn.AvgPool2d((1, 75), stride=(1, 15)), nn.Dropout(0.5),
        )
        with torch.no_grad():
            seq_len = self.cnn(torch.zeros(1, 1, chans, samples)).shape[-1]
        if use_transformer:
            enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
                                                     dropout=0.5, activation="gelu", batch_first=True)
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.fc1 = nn.Linear(seq_len * d_model, 32)
        self.act = nn.ELU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(32, n_classes)

    def forward(self, x):
        x = self.cnn(x)
        x = x.squeeze(2).permute(0, 2, 1)
        if self.use_transformer:
            x = self.transformer(x)
        x = x.reshape(x.size(0), -1)
        x = self.dropout(self.act(self.fc1(x)))
        return self.fc2(x)


# ==========================================================================
# 학습 / 평가
# ==========================================================================
def train_model(model, train_loader, val_loader, device, epochs, lr=1e-3, weight_decay=1e-3, log_lines=None, tag=""):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    pred = model(xb).argmax(1)
                    correct += (pred == yb).sum().item()
                    total += yb.size(0)
            if log_lines is not None:
                log(f"    [{tag}] epoch {epoch+1}/{epochs}  val_acc={100*correct/total:.2f}%", log_lines)
    return model


def evaluate_model(model, test_loader, device, class_names):
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            pred = model(xb.to(device)).argmax(1).cpu().numpy()
            all_pred.extend(pred)
            all_true.extend(yb.numpy())
    acc = accuracy_score(all_true, all_pred)
    cm = confusion_matrix(all_true, all_pred)
    report = classification_report(all_true, all_pred, target_names=class_names, digits=4)
    return acc, cm, report


def make_loaders(X, y, train_idx, test_idx, batch_size=64):
    Xtr = torch.tensor(X[train_idx]).unsqueeze(1)
    ytr = torch.tensor(y[train_idx])
    Xte = torch.tensor(X[test_idx]).unsqueeze(1)
    yte = torch.tensor(y[test_idx])
    return (DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True),
            DataLoader(TensorDataset(Xte, yte), batch_size=batch_size, shuffle=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--x", required=True, help="X.npy 경로 (n_epochs, n_channels, n_samples)")
    parser.add_argument("--y", required=True, help="y.npy 경로 (n_epochs,) 정수 라벨")
    parser.add_argument("--subject_ids", default=None, help="(선택) 피험자 ID npy 경로 - 강력 권장")
    parser.add_argument("--dataset_name", required=True, help="예: PhysioNet, BCI_IV_2a")
    parser.add_argument("--fs", type=float, required=True, help="샘플링 주파수 (예: PhysioNet=160, BCI_IV_2a=250)")
    parser.add_argument("--skip_filter", action="store_true", help="이미 필터링된 데이터라면 대역통과 필터 생략")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--test_frac", type=float, default=0.2)
    parser.add_argument("--ablation", action="store_true", help="Transformer 유무 어블레이션도 수행")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_lines = [f"[INFO] 디바이스: {device}", f"[INFO] 데이터셋: {args.dataset_name}"]
    print(log_lines[0]); print(log_lines[1])

    X_raw = np.load(args.x)
    y = np.load(args.y).astype(np.int64)
    subject_ids = np.load(args.subject_ids, allow_pickle=True) if args.subject_ids else None

    if X_raw.shape[0] != len(y):
        n = min(X_raw.shape[0], len(y))
        log(f"[경고] X({X_raw.shape[0]})와 y({len(y)}) 개수 불일치 -> 마지막 라벨을 잘라 {n}개로 맞춤. "
            f"원인을 반드시 확인할 것.", log_lines)
        X_raw, y = X_raw[:n], y[:n]
        if subject_ids is not None:
            subject_ids = subject_ids[:n]

    class_names = [f"Class_{c}" for c in sorted(np.unique(y))]
    n_classes = len(class_names)
    log(f"[INFO] X shape={X_raw.shape}, 클래스 수={n_classes}, 분포={ {int(c): int((y==c).sum()) for c in np.unique(y)} }", log_lines)

    X = preprocess_epochs(X_raw, fs=args.fs, apply_filter=not args.skip_filter)
    train_idx, test_idx, split_mode = make_split(y, subject_ids, test_frac=args.test_frac)
    log(f"[INFO] 분할 방식: {split_mode} / train {train_idx.sum()}개, test {test_idx.sum()}개", log_lines)

    chans, samples = X.shape[1], X.shape[2]
    train_loader, test_loader = make_loaders(X, y, train_idx, test_idx, args.batch_size)

    model_classes = {
        "EEGNet": EEGNet, "ShallowConvNet": ShallowConvNet, "DeepConvNet": DeepConvNet,
        "EEG-Conformer": lambda n, c, s: EEGConformer(n, c, s, use_transformer=True),
    }
    results = []
    conformer_cm, conformer_report = None, None
    for name, ctor in model_classes.items():
        log(f"\n[INFO] === {name} 학습 시작 ({args.dataset_name}) ===", log_lines)
        model = ctor(n_classes, chans, samples)
        model = train_model(model, train_loader, test_loader, device, epochs=args.epochs, log_lines=log_lines, tag=name)
        acc, cm, report = evaluate_model(model, test_loader, device, class_names)
        log(f"[결과] {name} 최종 테스트 정확도: {acc*100:.2f}%", log_lines)
        results.append({"Model": name, "Accuracy(%)": round(acc * 100, 2)})
        if name == "EEG-Conformer":
            conformer_cm, conformer_report = cm, report

    with open(f"results_table_{args.dataset_name}.csv", "w", encoding="utf-8") as f:
        f.write("Model,Accuracy(%)\n")
        for r in results:
            f.write(f"{r['Model']},{r['Accuracy(%)']}\n")
    np.savetxt(f"confusion_matrix_{args.dataset_name}.csv", conformer_cm, fmt="%d", delimiter=",",
               header=",".join(class_names), comments="")
    with open(f"classification_report_{args.dataset_name}.txt", "w", encoding="utf-8") as f:
        f.write(conformer_report)

    if args.ablation:
        log(f"\n[INFO] === 어블레이션(Transformer 유무) 시작 ===", log_lines)
        full_acc = results[-1]["Accuracy(%)"]
        m = EEGConformer(n_classes, chans, samples, use_transformer=False)
        m = train_model(m, train_loader, test_loader, device, epochs=args.epochs, log_lines=log_lines, tag="CNN-only")
        acc, _, _ = evaluate_model(m, test_loader, device, class_names)
        with open(f"ablation_{args.dataset_name}.csv", "w", encoding="utf-8") as f:
            f.write("Configuration,Accuracy(%),Delta_vs_full(pp)\n")
            f.write(f"Full model (CNN+Transformer),{full_acc},0.0\n")
            f.write(f"CNN-only (no Transformer),{round(acc*100,2)},{round(acc*100-full_acc,2)}\n")

    with open(f"train_log_{args.dataset_name}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    print("\n" + "=" * 60)
    print(f"[완료] {args.dataset_name} 결과가 저장되었습니다 (results_table_*, confusion_matrix_*, "
          f"classification_report_*, train_log_* 접두사 확인)")
    if not args.ablation:
        print("       (어블레이션은 --ablation 옵션으로 추가 실행 가능)")
    if subject_ids is None:
        print("       ⚠️  피험자 ID 없이 무작위 분할했습니다 - 결과 해석 시 데이터 누수 가능성을 반드시 언급하세요.")
    print("=" * 60)


if __name__ == "__main__":
    main()
