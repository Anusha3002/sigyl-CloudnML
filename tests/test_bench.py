from bench.run_bench import ordered_matches
from bench.summarize import pct


def test_ordered_matches_skips_strays_and_rejected_strokes():
    assert ordered_matches(["Ring", "Slash"], [None, "Ring", "Fang", "Slash"]) == 2
    assert ordered_matches(["Ring", "Slash", "Rise"], ["Ring", None, "Rise"]) == 2    # Slash missed, Rise still counted
    assert ordered_matches(["Ring"], []) == 0
    assert ordered_matches(["Ring", "Ring"], ["Ring"]) == 1


def test_percentiles():
    vals = [1, 2, 3, 4, 5]
    assert pct(vals, 50) == 3 and pct(vals, 0) == 1 and pct(vals, 100) == 5
    assert abs(pct(vals, 95) - 4.8) < 1e-9
