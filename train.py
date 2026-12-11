import argparse
import hashlib
from pathlib import Path

import kagglehub
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from transformers import AutoImageProcessor, AutoModelForImageClassification

from preprocessing import image_transform, preprocess_photo


BASE = Path(__file__).resolve().parent
MODEL_NAME = "facebook/deit-base-patch16-224"


class SkinDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as photo:
            image, _ = preprocess_photo(photo)
        return self.transform(image), label


def unique_samples(samples):
    seen = set()
    unique = []

    for path, label in samples:
        digest = hashlib.sha256(Path(path).read_bytes()).digest()
        if digest not in seen:
            seen.add(digest)
            unique.append((path, label))

    return unique


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = total = 0

    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(pixel_values=images).logits
            loss = criterion(logits, targets)

            if training:
                loss.backward()
                optimizer.step()

            size = targets.size(0)
            loss_sum += loss.item() * size
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += size

    return loss_sum / total, 100 * correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, default=BASE / "model")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    torch.manual_seed(42)
    dataset_dir = args.dataset or Path(
        kagglehub.dataset_download("shinynose/vitiligo")
    )
    dataset = ImageFolder(dataset_dir)

    if dataset.classes != ["healthy", "vitiligo"]:
        raise ValueError(f"Expected healthy/ and vitiligo/ folders. Got {dataset.classes}")

    samples = unique_samples(dataset.samples)
    train_samples, val_samples = train_test_split(
        samples,
        test_size=0.2,
        random_state=42,
        stratify=[label for _, label in samples],
    )

    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    train_loader = DataLoader(
        SkinDataset(train_samples, image_transform(processor, training=True)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        SkinDataset(val_samples, image_transform(processor)),
        batch_size=args.batch_size,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    id2label = dict(enumerate(dataset.classes))
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME,
        id2label=id2label,
        label2id=dataset.class_to_idx,
        ignore_mismatched_sizes=True,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
    criterion = torch.nn.CrossEntropyLoss()
    best_accuracy = -1.0

    print(f"Device: {device} | Train: {len(train_samples)} | Validation: {len(val_samples)}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train loss: {train_loss:.4f} | Train acc: {train_acc:.2f}% | "
            f"Val loss: {val_loss:.4f} | Val acc: {val_acc:.2f}%"
        )

        if val_acc > best_accuracy:
            args.output.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(args.output)
            processor.save_pretrained(args.output)
            best_accuracy = val_acc
            print(f"Saved checkpoint to {args.output}")


if __name__ == "__main__":
    main()