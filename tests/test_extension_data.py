
import pytest
import torch

from src.data_extra import get_dataset


def test_unknown_dataset():
    with pytest.raises(ValueError):
        get_dataset("unknown")


@pytest.mark.network
def test_amazon_photo():
    ds = get_dataset("amazon_photo", seed=0)
    data = ds["data"]

    assert data.num_nodes == 7650
    assert ds["num_features"] == 745
    assert ds["num_classes"] == 8

    assert int(data.train_mask.sum()) == 160
    assert int(data.val_mask.sum()) == 500
    assert int(data.test_mask.sum()) == 1000

    # Check that the three sets do not overlap
    assert not (data.train_mask & data.val_mask).any()
    assert not (data.train_mask & data.test_mask).any()
    assert not (data.val_mask & data.test_mask).any()


@pytest.mark.network
def test_reproducible_split():
    a = get_dataset("amazon_photo", seed=0)["data"]
    b = get_dataset("amazon_photo", seed=0)["data"]

    assert torch.equal(a.train_mask, b.train_mask)
    assert torch.equal(a.val_mask, b.val_mask)
    assert torch.equal(a.test_mask, b.test_mask)


@pytest.mark.network
def test_different_seeds():
    a = get_dataset("amazon_photo", seed=0)["data"]
    b = get_dataset("amazon_photo", seed=1)["data"]

    assert not torch.equal(a.train_mask, b.train_mask)
