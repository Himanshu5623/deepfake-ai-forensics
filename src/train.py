import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from dataset import DualBranchDataset
from model import CLASS_NAMES, DualBranchForensics


def make_loader(root: str, batch_size: int, shuffle: bool, augment: bool = False):
    dataset = DualBranchDataset(root, augment=augment)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                        num_workers=2, persistent_workers=True,
                        pin_memory=torch.cuda.is_available())
    return dataset, loader


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_total = 0.0
    all_labels = []
    all_predictions = []
    with torch.inference_mode():
        for spatial, frequency, labels in loader:
            spatial = spatial.to(device)
            frequency = frequency.to(device)
            labels = labels.to(device)
            logits = model(spatial, frequency)
            loss_total += criterion(logits, labels).item() * labels.size(0)
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(logits.argmax(dim=1).cpu().tolist())

    count = len(all_labels)
    report = classification_report(all_labels, all_predictions,
                                   target_names=CLASS_NAMES, zero_division=0)
    matrix = confusion_matrix(all_labels, all_predictions, labels=list(range(3)))
    accuracy = sum(a == b for a, b in zip(all_labels, all_predictions)) / max(count, 1)
    return loss_total / max(count, 1), accuracy, report, matrix


def main():
    parser = argparse.ArgumentParser(description="Train dual-branch deepfake forensics model")
    parser.add_argument("--train-dir", default="data/train")
    parser.add_argument("--val-dir", default="data/val")
    parser.add_argument("--test-dir", default=None)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--checkpoint", default="checkpoints/dual_branch_forensics.pt")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    train_dataset, train_loader = make_loader(args.train_dir, args.batch_size, True, augment=True)
    val_dataset, val_loader = make_loader(args.val_dir, args.batch_size, False, augment=False)
    print(f"Training samples: {len(train_dataset)} | Validation samples: {len(val_dataset)}")

    counts = [0] * len(CLASS_NAMES)
    for _, label in train_dataset.samples:
        counts[label] += 1
    total = sum(counts)
    class_weights = torch.tensor(
        [total / (len(CLASS_NAMES) * max(c, 1)) for c in counts],
        dtype=torch.float32,
        device=device,
    )

    model = DualBranchForensics(num_classes=3, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_accuracy = -1.0
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for spatial, frequency, labels in train_loader:
            spatial = spatial.to(device)
            frequency = frequency.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(spatial, frequency)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        val_loss, val_accuracy, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        train_loss = running_loss / max(seen, 1)
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} "
              f"| val_loss={val_loss:.4f} | val_accuracy={val_accuracy:.4%}")

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({
                "model_state": model.state_dict(),
                "class_names": CLASS_NAMES,
                "architecture": "EfficientNet-B0 + FFT Branch",
                "val_accuracy": val_accuracy,
            }, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")

    print(f"\nBest validation accuracy: {best_accuracy:.4%}")

    if args.test_dir:
        test_dataset, test_loader = make_loader(args.test_dir, args.batch_size, False)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        test_loss, test_accuracy, report, matrix = evaluate(model, test_loader, criterion, device)
        print(f"\nTest loss: {test_loss:.4f} | Test accuracy: {test_accuracy:.4%}")
        print(report)
        print("Confusion matrix (rows=true, columns=predicted):")
        print(matrix)


if __name__ == "__main__":
    main()
