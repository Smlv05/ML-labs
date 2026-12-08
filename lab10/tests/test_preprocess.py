"""Unit tests for preprocessing / input validation."""
import numpy as np
import pytest
import torch

from app.preprocess import (MEAN, STD, InputError, input_hash, to_model_tensor,
                            uint8_to_float, validate_image)


def test_valid_image_passes():
    arr = validate_image(np.random.rand(28, 28).tolist())
    assert arr.shape == (28, 28) and arr.dtype == np.float32


@pytest.mark.parametrize("shape", [(27, 28), (28, 27), (784,), (1, 28, 28), (32, 32)])
def test_wrong_shape_rejected(shape):
    with pytest.raises(InputError, match="shape"):
        validate_image(np.zeros(shape))


def test_ragged_rows_rejected():
    bad = [[0.0] * 28 for _ in range(27)] + [[0.0] * 10]
    with pytest.raises(InputError):
        validate_image(bad)


@pytest.mark.parametrize("value", [-0.1, 1.5, 255.0])
def test_out_of_range_rejected(value):
    img = np.zeros((28, 28))
    img[5, 5] = value
    with pytest.raises(InputError, match=r"\[0, 1\]"):
        validate_image(img)


def test_nan_rejected():
    img = np.zeros((28, 28))
    img[0, 0] = np.nan
    with pytest.raises(InputError, match="NaN"):
        validate_image(img)


def test_uint8_to_float_range():
    x = uint8_to_float(np.array([[0, 128, 255]], dtype=np.uint8))
    assert x.dtype == np.float32
    assert x.min() == 0.0 and x.max() == 1.0


def test_tensor_shape_and_normalisation():
    t = to_model_tensor(np.full((28, 28), MEAN, dtype=np.float32))
    assert t.shape == (1, 1, 28, 28) and t.dtype == torch.float32
    assert torch.allclose(t, torch.zeros_like(t), atol=1e-6)  # mean -> 0
    batch = to_model_tensor(np.ones((5, 28, 28), dtype=np.float32))
    assert batch.shape == (5, 1, 28, 28)
    assert torch.allclose(batch, torch.full_like(batch, (1 - MEAN) / STD))


def test_input_hash_deterministic():
    a = np.random.rand(28, 28).astype(np.float32)
    assert input_hash(a) == input_hash(a.copy())
    assert input_hash(a) != input_hash(a + 0.001)
