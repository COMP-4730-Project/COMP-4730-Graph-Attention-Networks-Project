
import torch
from pathlib import Path
from torch_geometric.datasets import Amazon, Coauthor
from torch_geometric.transforms import NormalizeFeatures, RandomNodeSplit


EXTRA = {
    "amazon_photo": (Amazon, "Photo"),
    "amazon_computers": (Amazon, "Computers"),
    "coauthor_cs": (Coauthor, "CS"),
    "coauthor_physics": (Coauthor, "Physics")
}


def get_dataset(name, root="data", seed=0):
    name = name.lower()

    if name not in EXTRA:
        raise ValueError(f"Unknown extra dataset: {name}")

    dataset_class, variant = EXTRA[name]

    dataset = dataset_class(
        root=str(Path(root) / name),
        name=variant,
        transform=NormalizeFeatures()
    )

    # Create reproducible train, validation and test splits
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)

        data = RandomNodeSplit(
            split="random",
            num_train_per_class=20,
            num_val=500,
            num_test=1000
        )(dataset[0])

    return {
        "name": name,
        "kind": "transductive",
        "data": data,
        "num_features": dataset.num_features,
        "num_classes": dataset.num_classes
    }
