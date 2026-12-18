import json
import os

FUSION_CONFIG = "ml_training/saved_models/fusion_config.json"

def load_config():
    with open(FUSION_CONFIG) as f:
        return json.load(f)

def fuse(text_score, voice_score, face_score):
    config = load_config()
    w = config["weights"]
    final = (
        w["text"] * text_score +
        w["voice"] * voice_score +
        w["face"] * face_score
    )
    final = max(0.0, min(1.0, final))
    thresholds = config["thresholds"]
    if final < thresholds["low"]:
        risk = "Low"
    elif final < thresholds["moderate"]:
        risk = "Moderate"
    else:
        risk = "High"
    return {
        "final_score": final,
        "risk_level": risk,
        "text_score": text_score,
        "voice_score": voice_score,
        "face_score": face_score
    }