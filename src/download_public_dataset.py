from pathlib import Path

from datasets import load_dataset
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"


def save_image(image, path: Path) -> bool:
    try:
        if not isinstance(image, Image.Image):
            image = Image.open(image) if hasattr(image, "read") else Image.fromarray(image)
        image.convert("RGB").save(path, format="JPEG", quality=92)
        return True
    except Exception:
        return False


def download_deepfake_subset(train_per_class: int = 600, val_per_class: int = 150):
    dataset = load_dataset("Hemg/deepfake-and-real-images", split="train", streaming=True)
    counts = {"train": {"real": 0, "manipulated": 0}, "val": {"real": 0, "manipulated": 0}}

    for row in dataset:
        label = int(row["label"])
        split = "train"
        target = train_per_class
        class_name = "real" if label == 1 else "manipulated"
        if counts["train"][class_name] >= target:
            split = "val"
            target = val_per_class
        if counts[split][class_name] >= target:
            continue

        path = DATA_ROOT / split / class_name / f"deepfake_{counts[split][class_name]:05d}.jpg"
        if save_image(row["image"], path):
            counts[split][class_name] += 1

        if all(counts[part][name] >= (train_per_class if part == "train" else val_per_class)
               for part in ("train", "val") for name in counts[part]):
            break

    return counts


def download_ai_art_subset(train_per_class: int = 600, val_per_class: int = 150):
    dataset = load_dataset("hmnshudhmn24/real-fake-ai-generated-art-images", split="train", streaming=True)
    counts = {"train": {"real": 0, "ai_generated": 0}, "val": {"real": 0, "ai_generated": 0}}

    for row in dataset:
        label = row.get("label")
        if isinstance(label, str):
            class_name = "real" if label.lower() in {"real", "authentic"} else "ai_generated"
        elif isinstance(label, int):
            class_name = "real" if label == 0 else "ai_generated"
        else:
            continue

        split = "train"
        target = train_per_class
        if counts["train"][class_name] >= target:
            split = "val"
            target = val_per_class
        if counts[split][class_name] >= target:
            continue

        path = DATA_ROOT / split / class_name / f"ai_art_{counts[split][class_name]:05d}.jpg"
        if save_image(row["image"], path):
            counts[split][class_name] += 1

        if all(counts[part][name] >= (train_per_class if part == "train" else val_per_class)
               for part in ("train", "val") for name in counts[part]):
            break

    return counts


def main():
    for split in ("train", "val"):
        for class_name in ("real", "ai_generated", "manipulated"):
            (DATA_ROOT / split / class_name).mkdir(parents=True, exist_ok=True)

    print("Downloading public deepfake/manipulated and real images...")
    deepfake_counts = download_deepfake_subset()
    print("Downloading public AI-generated and real art images...")
    ai_counts = download_ai_art_subset()

    print("Deepfake subset:", deepfake_counts)
    print("AI art subset:", ai_counts)
    print("Dataset is ready under:", DATA_ROOT)


if __name__ == "__main__":
    main()
