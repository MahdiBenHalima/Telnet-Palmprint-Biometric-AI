import numpy as np
import pytest
from palmprint_ai.matching import Gallery, build_template, unit_rows
from palmprint_ai.demo import run, synthetic_gallery

def test_template():
    x = np.tile(np.eye(512)[0],(20,1))
    assert np.isclose(np.linalg.norm(build_template(x)),1)

def test_enrollment_count():
    with pytest.raises(ValueError):
        build_template(np.eye(512)[:19])

@pytest.mark.parametrize("x",[np.zeros(512),np.ones(511),np.full(512,np.nan)])
def test_invalid_vector(x):
    with pytest.raises(ValueError):
        unit_rows(x)

def test_rank_and_threshold():
    g=synthetic_gallery()
    assert g.search(np.eye(512)[0])[0].label=="synthetic-A"
    assert run()["known"]["accepted"]
    assert not run()["unknown"]["accepted"]

def test_k_clamp():
    assert len(synthetic_gallery().search(np.eye(512)[0],99))==3

def test_duplicate_labels():
    with pytest.raises(ValueError):
        Gallery(["a","a"],np.eye(512)[:2])

def test_api():
    from fastapi.testclient import TestClient
    from palmprint_ai.api import app
    client=TestClient(app)
    assert client.get("/health").status_code==200
    assert client.get("/demo/recognition").json()["known"]["accepted"]
