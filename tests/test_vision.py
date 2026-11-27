import pytest
np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("torchvision")
from palmprint_ai.vision import crop_roi, preprocess, PalmEncoder

def test_crop():
    image=np.zeros((80,90,3),dtype=np.uint8)
    roi=crop_roi(image,[[0,0,10,10],[-5,-4,100,90]],[.1,.9])
    assert roi.shape==(224,224,3)

def test_no_detection():
    assert crop_roi(np.zeros((8,8,3),dtype=np.uint8),[],[]) is None

def test_tensor():
    assert tuple(preprocess(np.zeros((8,8,3),dtype=np.uint8)).shape)==(1,3,224,224)

def test_encoder_shape():
    import torch
    model=PalmEncoder().eval()
    with torch.inference_mode():
        v=model(torch.zeros(1,3,224,224))
    assert tuple(v.shape)==(1,512)
    assert torch.isfinite(v).all()

def test_faiss_parity():
    pytest.importorskip("faiss")
    from palmprint_ai.demo import synthetic_gallery
    q=np.eye(512)[0]
    a=synthetic_gallery().search(q,1)[0]
    b=synthetic_gallery("faiss").search(q,1)[0]
    assert a.label==b.label
    assert a.similarity==pytest.approx(b.similarity,abs=1e-5)
