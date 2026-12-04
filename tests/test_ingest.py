import pytest

from ingest.cli import bounds, slug


def test_slug():
    assert slug("Me at the zoo") == "me_at_the_zoo"
    assert slug("Café — Nuits Sonores 2026 (Live!)") == "cafe_nuits_sonores_2026_live"
    assert slug("???") == "video" and len(slug("a" * 200)) == 60


def test_equal_parts():
    b = bounds(100.0, 3)
    assert b[0][0] == 0 and b[-1][1] == 100.0 and all(x[1] == y[0] for x, y in zip(b, b[1:]))
    assert [round(e - s, 3) for s, e in b] == pytest.approx([33.333] * 3, abs=1e-3)
    assert bounds(42.0, 1) == [(0.0, 42.0)]
