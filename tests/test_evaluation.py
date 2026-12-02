import numpy as np
from palmprint_ai.synthetic import vector_protocol, texture_image
from palmprint_ai.evaluation import evaluate

def test_protocol():
    report=evaluate(*vector_protocol(classes=4,probes=3))
    assert report["known_count"]==12
    assert report["unknown_count"]==3
    assert 0<=report["approximate_eer"]<=1
    assert report["rank_1"]<=report["rank_5"]<=1

def test_textures():
    a=texture_image(1,2,size=64)
    assert a.shape==(64,64,3)
    assert a.dtype==np.uint8
    assert np.array_equal(a,texture_image(1,2,size=64))
    assert not np.array_equal(a,texture_image(1,3,size=64))
