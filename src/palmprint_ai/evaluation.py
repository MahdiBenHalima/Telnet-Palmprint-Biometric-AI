"""Protocol metrics for artificial vectors; no biometric performance claims."""
import argparse
import json
import numpy as np
from .synthetic import vector_protocol

def evaluate(gallery, probes, labels, unknown, thresholds=None):
    labels = list(labels)
    if len(probes) != len(labels) or not labels or not len(unknown):
        raise ValueError("Nonempty aligned evaluation sets required")
    rankings = [gallery.search(p, 5) for p in probes]
    correct = np.array([r[0].label == y for r,y in zip(rankings, labels)])
    known_scores = np.array([next(m.similarity for m in gallery.search(p,len(gallery.labels)) if m.label==y) for p,y in zip(probes,labels)])
    impostor_scores = np.array([gallery.search(p,1)[0].similarity for p in unknown])
    thresholds = np.linspace(-1,1,201) if thresholds is None else thresholds
    curve = [{"threshold":float(t),"false_accept_rate":float(np.mean(impostor_scores>=t)),"false_reject_rate":float(np.mean(known_scores<t))} for t in thresholds]
    if not curve:
        raise ValueError("Threshold grid must not be empty")
    closest = min(curve,key=lambda r:abs(r["false_accept_rate"]-r["false_reject_rate"]))
    return {"protocol":"artificial_vectors_only","rank_1":float(correct.mean()),
            "rank_5":float(np.mean([any(m.label==y for m in r) for r,y in zip(rankings,labels)])),
            "known_count":len(labels),"unknown_count":len(unknown),
            "approximate_eer":(closest["false_accept_rate"]+closest["false_reject_rate"])/2,
            "eer_threshold":closest["threshold"],"threshold_curve":curve}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default=None)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    result=evaluate(*vector_protocol(seed=a.seed))
    content=json.dumps(result,indent=2)
    if a.output:
        from pathlib import Path
        Path(a.output).write_text(content,encoding="utf-8")
    else:
        print(content)

if __name__=="__main__":
    main()
