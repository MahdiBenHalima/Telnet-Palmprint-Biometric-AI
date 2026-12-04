import numpy as np
from services.template_service import TemplateService


def test_template_unit_norm_and_similarity():
    service = TemplateService()
    embeddings = [np.array([1.,0.]), np.array([0.8,0.6])]
    result = service.create_template(embeddings)
    assert result.shape == (1,2)
    assert np.isclose(np.linalg.norm(result),1)
    assert np.isclose(service.similarity(result,result),1)


def test_invalid_template_rejected():
    service = TemplateService()
    try:
        service.create_template([np.zeros(2)])
    except ValueError:
        return
    raise AssertionError("zero vector should be rejected")
