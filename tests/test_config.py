from app.config import COLORS


def _relative_luminance(color: str) -> float:
    channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        channel / 12.92
        if channel <= 0.04045
        else ((channel + 0.055) / 1.055) ** 2.4
        for channel in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast_ratio(foreground: str, background: str) -> float:
    lighter, darker = sorted(
        (_relative_luminance(foreground), _relative_luminance(background)),
        reverse=True,
    )
    return (lighter + 0.05) / (darker + 0.05)


def test_text_and_status_colors_meet_wcag_aa_on_app_surfaces():
    for foreground in ("ink", "muted", "teal", "coral", "gold", "blue"):
        for background in ("paper", "panel"):
            assert _contrast_ratio(COLORS[foreground], COLORS[background]) >= 4.5
    assert _contrast_ratio(COLORS["teal"], COLORS["control"]) >= 4.5
    assert _contrast_ratio(COLORS["teal_light"], COLORS["ink"]) >= 4.5
