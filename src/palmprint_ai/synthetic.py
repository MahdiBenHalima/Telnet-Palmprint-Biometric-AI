"""Procedural geometric textures: no human images or identity records."""
import numpy as np
from .matching import DIMENSION, build_template, Gallery

def vector_protocol(classes=6, probes=12, seed=42, noise=0.035):
    if not 2 <= classes < DIMENSION or probes < 1 or noise < 0:
        raise ValueError("Invalid protocol parameters")
    rng = np.random.default_rng(seed)
    centers = np.eye(DIMENSION, dtype=np.float32)[:classes+1]
    labels = [f"synthetic-{i:03d}" for i in range(classes)]
    templates = [build_template(c + rng.normal(0, noise, (20, DIMENSION))) for c in centers[:-1]]
    known = np.concatenate([c + rng.normal(0, noise, (probes, DIMENSION)) for c in centers[:-1]])
    unknown = centers[-1] + rng.normal(0, noise, (probes, DIMENSION))
    return Gallery(labels, templates), known, np.repeat(labels, probes), unknown

def texture_image(category, sample, size=224, seed=42):
    """Artificial stripe and wave patterns for software testing, not palmprints."""
    if category < 0 or sample < 0 or size < 32:
        raise ValueError("Invalid texture parameters")
    rng = np.random.default_rng(np.random.SeedSequence([seed, category, sample]))
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    angle = category * 0.61
    u = x*np.cos(angle)+y*np.sin(angle)
    v = -x*np.sin(angle)+y*np.cos(angle)
    pattern = np.sin((7+category)*np.pi*u+2*np.sin(3*v)+rng.uniform(-.3,.3))
    image = np.clip(120+55*pattern+rng.normal(0,8,pattern.shape),0,255).astype(np.uint8)
    return np.repeat(image[...,None],3,axis=2)
