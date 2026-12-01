"""Wspolne ustawienia testow."""

import pytest

import app.decision as decision


@pytest.fixture(autouse=True)
def _bez_ramki_z_migania(monkeypatch):
    """Testy sprawdzaja ramke belki z detektora; ramka z migania (domyslnie wlaczona) tylko tam,
    gdzie test wlacza ja sam (LIGHTBAR_FLASH_BOX)."""
    monkeypatch.setattr(decision, "LIGHTBAR_FLASH_BOX", False)
