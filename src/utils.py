from pathlib import Path


def split_siblings(train_path):
    train_path = Path(train_path)
    if not train_path.stem.endswith("_train"):
        raise ValueError(f"expected a file ending in _train, got {train_path.name}")
    prefix = train_path.stem.removesuffix("_train")
    paths = {name: train_path.with_name(f"{prefix}_{name}{train_path.suffix}") for name in ["train", "val", "test"]}
    return paths, prefix