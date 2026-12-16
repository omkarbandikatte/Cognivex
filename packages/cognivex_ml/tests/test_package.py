import cognivex_ml


def test_version_is_exposed() -> None:
    assert cognivex_ml.__version__ == "0.1.0"
