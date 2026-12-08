"""Regression test: accuracy on the fixed 1000 test images >= Lab 8 accuracy - 0.02."""
from app.config import MODEL_PATH, regression_threshold
from app.model import load_model, predict_proba
from app.preprocess import to_model_tensor, uint8_to_float


def test_accuracy_not_below_threshold(test_set):
    x, y = test_set
    assert len(y) == 1000
    probs = predict_proba(load_model(MODEL_PATH), to_model_tensor(uint8_to_float(x)))
    acc = float((probs.argmax(1) == y).mean())
    thr = regression_threshold()
    print(f"accuracy={acc:.4f} threshold={thr:.4f}")
    assert acc >= thr, f"accuracy {acc:.4f} < threshold {thr:.4f}"
