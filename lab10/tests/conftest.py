import os

import numpy as np
import pytest

from app.config import TEST_SET_PATH


@pytest.fixture(scope="session")
def log_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("logs")
    os.environ["LAB10_LOG_DIR"] = str(d)  # tests never write into the real logs/
    return d


@pytest.fixture(scope="session")
def client(log_dir):
    from fastapi.testclient import TestClient

    from app.main import app
    with TestClient(app) as c:  # "with" runs the startup -> model loaded once
        yield c


@pytest.fixture(scope="session")
def test_set():
    d = np.load(TEST_SET_PATH)
    return d["x"], d["y"]


@pytest.fixture
def valid_image(test_set):
    return (test_set[0][0].astype(np.float32) / 255.0).tolist()
