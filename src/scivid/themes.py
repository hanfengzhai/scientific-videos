from dataclasses import dataclass


@dataclass(frozen=True)
class StyleTokens:
    name: str
    bg: str
    ink: str
    accent: str
    accent_alt: str
    highlight: str
    font: str
    zoom_pip_width: float

    def __post_init__(self):
        if not self.name:
            raise ValueError("theme name is required")
        for field_name in ("bg", "ink", "accent", "accent_alt", "highlight"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.startswith("#") or len(value) != 7:
                raise ValueError(f"{field_name} must be a #RRGGBB color")
        if self.font != "Latin Modern Roman":
            raise ValueError("font must be Latin Modern Roman")
        if not (0.10 <= float(self.zoom_pip_width) <= 0.40):
            raise ValueError("zoom_pip_width must sit between 0.10 and 0.40")

    def as_dict(self):
        return {
            "name": self.name, "bg": self.bg, "ink": self.ink, "accent": self.accent,
            "accent_alt": self.accent_alt, "highlight": self.highlight, "font": self.font,
            "zoom_pip_width": self.zoom_pip_width}


SLATE_3B1B = StyleTokens(
    name="slate_3b1b", bg="#11151C", ink="#F4F6F9", accent="#58C4DD",
    accent_alt="#FC6255", highlight="#F7C948", font="Latin Modern Roman",
    zoom_pip_width=0.22)

PAPER_LIGHT = StyleTokens(
    name="paper_light", bg="#FAF8F5", ink="#000000", accent="#1B3A6B",
    accent_alt="#8C2D19", highlight="#B45309", font="Latin Modern Roman",
    zoom_pip_width=0.22)

THEMES = {"slate_3b1b": SLATE_3B1B, "paper_light": PAPER_LIGHT}


def load_theme(name):
    if name not in THEMES:
        raise ValueError(f"unknown theme: {name}")
    return THEMES[name]
