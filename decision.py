def decide(emotion, intensity, stress, energy, time):

    if stress >= 4 and intensity >= 4:
        return "box_breathing", "now"

    if emotion == "anxious":
        return "grounding", "within_15_min"

    if energy <= 2:
        return "rest", "now"

    if energy >= 4 and stress <= 2:
        return "deep_work", "now"

    if time == "night":
        return "light_planning", "tomorrow_morning"

    return "movement", "later_today"