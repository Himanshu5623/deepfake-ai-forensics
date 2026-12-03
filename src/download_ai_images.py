import shutil
from pathlib import Path

from huggingface_hub import snapshot_download


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"


def collect_images(source: Path, train_count: int = 600, val_count: int = 150):
    if not source.exists():
        raise FileNotFoundError(f"AI dataset folder not found: {source}")

    images = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if len(images) < train_count + val_count:
        raise RuntimeError(f"Only {len(images)} images found; need {train_count + val_count}")

    train_dir = DATA_ROOT / "train" / "ai_generated"
    val_dir = DATA_ROOT / "val" / "ai_generated"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    for index, path in enumerate(images[:train_count]):
        shutil.copy2(path, train_dir / f"ai_generated_{index:05d}.jpg")

    for index, path in enumerate(images[train_count:train_count + val_count]):
        shutil.copy2(path, val_dir / f"ai_generated_{index:05d}.jpg")


if __name__ == "__main__":
    print("Downloading public AI-generated art dataset...")
    snapshot = Path(snapshot_download(
        repo_id="hmnshudhmn24/real-fake-ai-generated-art-images",
        repo_type="dataset",
        local_dir=DATA_ROOT / "_ai_generated_download",
    ))

    fake_folder = snapshot / "Data" / "FAKE"
    if not fake_folder.exists():
        fake_folder = snapshot / "data" / "fake"
    if not fake_folder.exists():
        fake_folder = next((p for p in snapshot.rglob("*") if p.is_dir() and p.name.lower() == "fake"), None)

    if fake_folder is None:
        raise RuntimeError(f"Could not find the FAKE class folder under {snapshot}")

    collect_images(fake_folder)
    print("AI-generated images added to data/train/ai_generated and data/val/ai_generated")
