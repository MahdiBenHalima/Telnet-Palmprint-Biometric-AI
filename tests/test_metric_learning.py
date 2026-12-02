import pytest
torch=pytest.importorskip("torch")
from palmprint_ai.metric_learning import ArcFaceHead

def test_arcface_gradient():
    x=torch.randn(4,512,requires_grad=True)
    y=torch.tensor([0,1,2,0])
    head=ArcFaceHead(512,3)
    logits=head(x,y)
    assert logits.shape==(4,3)
    torch.nn.functional.cross_entropy(logits,y).backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(head.weight.grad).all()
