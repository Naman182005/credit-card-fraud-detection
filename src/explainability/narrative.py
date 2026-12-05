MINIMUM_EFFECT = 0.005


def _position(item: dict) -> str:
    if item["value"] > item["typical_high"]:
        return "above the usual range"
    if item["value"] < item["typical_low"]:
        return "below the usual range"
    return "within the usual range"


def _label(feature: str) -> str:
    if feature == "Amount":
        return "Transaction amount"
    if feature == "Time":
        return "Transaction time"
    return f"Anonymised component {feature}"


def describe_factor(item: dict) -> str:
    direction = "raised" if item["contribution"] > 0 else "lowered"
    return (
        f"{_label(item['feature'])} = {item['value']:.2f} ({_position(item)}) "
        f"{direction} the score by {100 * abs(item['contribution']):.1f} points."
    )


def build_narrative(explanation: dict, flagged: bool, threshold: float, top: int) -> dict:
    meaningful = [
        item for item in explanation["contributions"] if abs(item["contribution"]) >= MINIMUM_EFFECT
    ][:top]
    score = explanation["score"]
    if flagged:
        summary = (
            f"Flagged as suspicious: the model score of {score:.1%} is at or above "
            f"the review threshold of {threshold:.1%}."
        )
    else:
        summary = (
            f"Not flagged: the model score of {score:.1%} is below "
            f"the review threshold of {threshold:.1%}."
        )
    raising = [item["feature"] for item in meaningful if item["contribution"] > 0][:3]
    if flagged and raising:
        summary += f" The main factors pushing the score up were {', '.join(raising)}."
    return {"summary": summary, "factors": [describe_factor(item) for item in meaningful]}
