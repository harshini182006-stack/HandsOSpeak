SIGNS = (
    "hello",
    "yes",
    "no",
    "thank_you",
    "please",
    "sorry",
    "help",
    "stop",
    "come",
    "go",
    "eat",
    "drink",
    "water",
    "love",
    "good",
    "bad",
    "home",
    "school",
    "friend",
    "understand",
    "food",
    "okay",
    "want",
    "need",
    "where",
)

OTHER_LABEL = "other"
ALL_LABELS = (*SIGNS, OTHER_LABEL)
RECOMMENDED_CLIPS_PER_LABEL = 3
FEATURE_COLUMNS = [
    f"{axis}{index}"
    for index in range(21)
    for axis in ("x", "y", "z")
]
