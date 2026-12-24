from modules.futures_trading.config.futures_config_manager import _coerce


def test_a_cleared_number_is_no_value_and_a_cleared_text_stays_text():
    assert _coerce("", "float") is None
    assert _coerce("", "string") == ""
    assert _coerce("5", "int") == "5"
