from mathkit.numbers import factorial, gcd, is_prime


def test_factorial_small():
    assert factorial(0) == 1
    assert factorial(1) == 1


def test_factorial_five():
    result = factorial(5)
    assert result == 120, f"expected 120, got {result}"


def test_is_prime_small():
    assert [n for n in range(10) if is_prime(n)] == [2, 3, 5, 7]


def test_is_prime_squares():
    for n in (9, 25, 49):
        assert not is_prime(n), f"is_prime({n}) should be False"


def test_gcd():
    assert gcd(12, 18) == 6
    assert gcd(7, 0) == 7
