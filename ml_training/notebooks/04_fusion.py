import os
import json
import numpy as np

# ============================================================
# CONFIG
# ============================================================
MODELS_DIR = "ml_training/saved_models"
FUSION_OUTPUT = os.path.join(MODELS_DIR, "fusion_config.json")

# Weights (sum = 1.0)
WEIGHTS = {
    "text": 0.4,
    "voice": 0.3,
    "face": 0.3
}

# Risk thresholds
THRESHOLDS = {
    "low": 0.4,       # score < 0.4 -> Low risk
    "moderate": 0.7   # 0.4 <= score < 0.7 -> Moderate risk
                      # score >= 0.7 -> High risk
}

# ============================================================
# LOAD INDIVIDUAL MODEL METRICS
# ============================================================
def load_metrics():
    metrics = {}
    for modality in ["text", "voice", "face"]:
        path = os.path.join(MODELS_DIR, f"{modality}_model", "metrics.json")
        if os.path.exists(path):
            with open(path) as f:
                metrics[modality] = json.load(f)
        else:
            print(f"[WARN] {path} not found, using default metrics")
            metrics[modality] = {"accuracy": 0.5, "f1": 0.5}
    return metrics

# ============================================================
# FUSION FUNCTION
# ============================================================
def fuse_scores(text_score, voice_score, face_score):
    """
    Weighted late fusion.
    Each input score should be probability of depression (0 to 1).
    Returns final score and risk level.
    """
    final_score = (
        WEIGHTS["text"] * text_score +
        WEIGHTS["voice"] * voice_score +
        WEIGHTS["face"] * face_score
    )
    final_score = float(np.clip(final_score, 0, 1))

    if final_score < THRESHOLDS["low"]:
        risk = "Low"
    elif final_score < THRESHOLDS["moderate"]:
        risk = "Moderate"
    else:
        risk = "High"

    return {
        "final_score": final_score,
        "risk_level": risk,
        "modality_scores": {
            "text": text_score,
            "voice": voice_score,
            "face": face_score
        },
        "weights": WEIGHTS
    }

# ============================================================
# SAVE CONFIG
# ============================================================
def save_config():
    config = {
        "weights": WEIGHTS,
        "thresholds": THRESHOLDS,
        "modalities": ["text", "voice", "face"],
        "fusion_type": "weighted_late_fusion"
    }
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(FUSION_OUTPUT, "w") as f:
        json.dump(config, f, indent=2)
    print(f"✅ Fusion config saved to {FUSION_OUTPUT}")
    return config

# ============================================================
# DEMO TEST
# ============================================================
def demo():
    print("=" * 60)
    print("MULTIMODAL FUSION DEMO")
    print("=" * 60)

    print("\nWeights:", WEIGHTS)
    print("Thresholds:", THRESHOLDS)

    # Test cases
    cases = [
        ("High depression", 0.85, 0.80, 0.75),
        ("Moderate depression", 0.55, 0.45, 0.50),
        ("Low depression", 0.15, 0.20, 0.10),
        ("Mixed signals", 0.30, 0.70, 0.50),
    ]

    for name, t, v, f in cases:
        result = fuse_scores(t, v, f)
        print(f"\n--- {name} ---")
        print(f"  Text: {t:.2f} | Voice: {v:.2f} | Face: {f:.2f}")
        print(f"  Final Score: {result['final_score']:.3f}")
        print(f"  Risk Level: {result['risk_level']}")

    print("\n" + "=" * 60)

if __name__ == "__main__":
    save_config()
    load_metrics()
    demo()