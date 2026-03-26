import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==============================================================================
try:
    from models import AFDNet
except ImportError:
    raise ImportError("❌")
# ==============================================================================


plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_single_experiment(X_ir, X_ra, y, num_classes, seed, epochs, batch_size, device):
    set_seed(seed)


    X_ir_train, X_ir_test, X_ra_train, X_ra_test, y_train, y_test = train_test_split(
        X_ir, X_ra, y, test_size=0.3, stratify=y, random_state=seed
    )


    scaler_ir = StandardScaler().fit(X_ir_train)
    scaler_ra = StandardScaler().fit(X_ra_train)

    X_ir_train = scaler_ir.transform(X_ir_train)
    X_ir_test = scaler_ir.transform(X_ir_test)
    X_ra_train = scaler_ra.transform(X_ra_train)
    X_ra_test = scaler_ra.transform(X_ra_test)


    train_ds = TensorDataset(torch.FloatTensor(X_ir_train), torch.FloatTensor(X_ra_train), torch.LongTensor(y_train))
    test_ds = TensorDataset(torch.FloatTensor(X_ir_test), torch.FloatTensor(X_ra_test), torch.LongTensor(y_test))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)


    model = AFDNet(num_classes=num_classes).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)


    unique, counts = np.unique(y_train, return_counts=True)
    class_weights = torch.ones(num_classes, dtype=torch.float).to(device)
    for c_idx, c_count in zip(unique, counts):
        if c_idx < num_classes:
            class_weights[c_idx] = len(y_train) / c_count

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_test_acc = 0.0


    for epoch in range(epochs):
        model.train()
        for ir, ra, label in train_loader:
            ir, ra, label = ir.to(device), ra.to(device), label.to(device)
            optimizer.zero_grad()
            output = model(ir, ra)
            loss = criterion(output, label)
            loss.backward()
            optimizer.step()


        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for ir, ra, label in test_loader:
                ir, ra = ir.to(device), ra.to(device)
                output = model(ir, ra)
                preds.extend(torch.argmax(output, dim=1).cpu().numpy())
                targets.extend(label.numpy())
        acc = accuracy_score(targets, preds)

        if acc > best_test_acc:
            best_test_acc = acc

    return best_test_acc


# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AFD-Net Stability Test")
    parser.add_argument('--ir_path', type=str, default='data/ir_spectra.xlsx', help='Path to IR data')
    parser.add_argument('--ra_path', type=str, default='data/ra_spectra.xlsx', help='Path to Raman data')
    parser.add_argument('--repeats', type=int, default=50, help='Number of repeat experiments')
    parser.add_argument('--epochs', type=int, default=150, help='Epochs per run')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Starting Repeated Random Sub-sampling ({args.repeats} times) on {device}...")


    if not os.path.exists(args.ir_path) or not os.path.exists(args.ra_path):
        print(f"⚠️ Warning: Data files not found at specified paths.")
        print("ℹ️ Generating DUMMY DATA for demonstration purposes...")
        y = np.random.randint(0, 5, 135)
        X_ir = np.random.rand(135, 880)
        X_ra = np.random.rand(135, 3000)
        num_classes = 5
    else:
        print(f"✅ Loading real data from {args.ir_path} and {args.ra_path}...")
        ir_df = pd.read_excel(args.ir_path, header=None)
        ra_df = pd.read_excel(args.ra_path, header=None)

        raw_y = ir_df.iloc[:, 0].values

        le = LabelEncoder()
        y = le.fit_transform(raw_y)
        num_classes = len(le.classes_)
        print(f"📌 Detected {num_classes} classes: {le.classes_}")

        X_ir = ir_df.iloc[:, 1:].values
        X_ra = ra_df.iloc[:, 1:].values

    accuracies = []

    for i in tqdm(range(args.repeats), desc="Stability Test"):
        current_seed = i * 13 + 42
        acc = run_single_experiment(X_ir, X_ra, y, num_classes, current_seed, args.epochs, args.batch_size, device)
        accuracies.append(acc)

    accuracies = np.array(accuracies)
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    min_acc = np.min(accuracies)
    max_acc = np.max(accuracies)

    print("\n" + "=" * 60)
    print(f"📊 STABILITY ANALYSIS RESULTS (n={args.repeats})")
    print("=" * 60)
    print(f"Mean Accuracy: {mean_acc:.4f}")
    print(f"Std Deviation: {std_acc:.4f}")
    print(f"Min Accuracy:  {min_acc:.4f}")
    print(f"Max Accuracy:  {max_acc:.4f}")
    print("=" * 60)


    plt.figure(figsize=(8, 6), dpi=300)
    plt.boxplot(accuracies, patch_artist=True,
                boxprops=dict(facecolor='#E6E6FA', color='blue'),
                medianprops=dict(color='red', linewidth=2))

    x_jitter = np.random.normal(1, 0.04, size=len(accuracies))
    plt.scatter(x_jitter, accuracies, alpha=0.6, color='gray', s=20)

    plt.title(f'Model Stability Analysis (n={args.repeats})', fontsize=14)
    plt.ylabel('Accuracy', fontsize=12)
    plt.xticks([1], ['AFD-Net'])
    plt.grid(True, linestyle='--', alpha=0.5)

    stats_text = f'Mean: {mean_acc:.2%}\nStd: ±{std_acc:.2%}'
    plt.text(1.1, mean_acc, stats_text, fontsize=12, bbox=dict(facecolor='white', alpha=0.8))

    plt.savefig('stability_boxplot.png')
    print("✅ Plot saved as stability_boxplot.png")