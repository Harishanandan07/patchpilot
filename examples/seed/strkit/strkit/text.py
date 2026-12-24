"""String helpers."""


def is_palindrome(s):
    cleaned = [c.lower() for c in s if c.isalnum()]
    return cleaned == cleaned[::-1]


def word_count(s):
    return len(s.split())


def shorten(s, n):
    """Cut s to at most n characters, ending with '...' if it was cut."""
    if n < 3:
        raise ValueError("n must be at least 3")
    if len(s) <= n:
        return s
    return s[: n - 3] + "..."
