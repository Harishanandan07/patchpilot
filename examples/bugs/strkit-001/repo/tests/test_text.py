from strkit.text import is_palindrome, shorten, word_count


def test_palindrome():
    assert is_palindrome("Never odd or even")
    assert not is_palindrome("pipeline")


def test_word_count():
    assert word_count("one  two three") == 3


def test_shorten_long():
    assert shorten("hello world", 8) == "hello..."


def test_shorten_short_text_unchanged():
    result = shorten("hi", 5)
    assert result == "hi", f"expected 'hi', got {result!r}"
