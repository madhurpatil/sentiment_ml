def compute_uncertainty(confidence, intensity):
    if confidence < 0.6 or intensity == 3:
        return 1
    return 0