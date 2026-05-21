import pytest
from pip_code.context.token_count import estimate_tokens, count_tokens, get_token_counter


class TestEstimateTokens:
    def test_empty_string(self):
        assert estimate_tokens("") == 0

    def test_ascii_only(self):
        result = estimate_tokens("hello world")
        assert result >= 1

    def test_chinese_only(self):
        result = estimate_tokens("你好世界")
        assert result >= 1

    def test_mixed_ascii_chinese(self):
        text = "hello 你好"
        result = estimate_tokens(text)
        assert result >= 2

    def test_long_text_proportional(self):
        """Longer text should produce proportionally more tokens."""
        short = estimate_tokens("a" * 100)
        long = estimate_tokens("a" * 1000)
        assert long > short * 8

    def test_chinese_more_tokens_than_ascii(self):
        """Same char count, Chinese should yield more tokens than ASCII."""
        ascii_result = estimate_tokens("a" * 100)
        cjk_result = estimate_tokens("好" * 100)
        assert cjk_result > ascii_result


class TestCountTokens:
    def test_empty_string(self):
        assert count_tokens("") == 0

    def test_basic_text(self):
        result = count_tokens("hello world")
        assert result > 0

    def test_model_parameter_accepted(self):
        """count_tokens should accept model_name without error."""
        result = count_tokens("hello", model_name="deepseek-chat")
        assert result > 0


class TestGetTokenCounter:
    def test_returns_none_for_unknown_model(self):
        """Should not crash on unknown model names."""
        result = get_token_counter("")
        # May return None or an encoder — either is fine
        assert result is None or callable(result)
