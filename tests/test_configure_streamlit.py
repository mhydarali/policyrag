from __future__ import annotations

import pytest

from scripts.configure_streamlit import public_origin


def test_private_https_origin_is_accepted():
    assert public_origin("https://demo.example.ts.net:8443") == (
        "https://demo.example.ts.net:8443",
        "demo.example.ts.net",
        8443,
    )


@pytest.mark.parametrize(
    "value",
    [
        "http://demo.example.ts.net:8443",
        "https://demo.example.ts.net:8443/path",
        "https://demo.example.ts.net:8443/#fragment",
        "https://user:pass@demo.example.ts.net:8443",
    ],
)
def test_non_origin_values_are_rejected(value):
    with pytest.raises(ValueError):
        public_origin(value)
