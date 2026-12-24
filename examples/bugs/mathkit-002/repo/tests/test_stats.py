from mathkit.stats import clamp, mean, median


def test_mean_basic():
    assert mean([1, 2, 3, 4]) == 2.5


def test_mean_empty():
    try:
        mean([])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_median_odd():
    assert median([3, 1, 2]) == 2


def test_median_even():
    result = median([4, 1, 3, 2])
    assert result == 2.5, f"expected 2.5, got {result}"


def test_clamp():
    assert clamp(5, 0, 10) == 5
    assert clamp(-1, 0, 10) == 0
    assert clamp(11, 0, 10) == 10
