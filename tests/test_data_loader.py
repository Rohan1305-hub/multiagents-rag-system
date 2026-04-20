import pytest

from utils.data_loader import load_text, load_url


def test_load_url_invalid_format_raises_value_error():
    with pytest.raises(ValueError):
        load_url("not-a-valid-url")


def test_load_url_missing_scheme_raises_value_error():
    with pytest.raises(ValueError):
        load_url("www.example.com")


def test_load_text_empty_input_raises_value_error():
    with pytest.raises(ValueError):
        load_text("")
