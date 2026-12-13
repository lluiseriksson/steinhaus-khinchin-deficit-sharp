"""Prose hygiene for the paper: no en/em dashes, no TODO markers."""
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "paper" / "main.tex"


def test_no_unicode_dashes():
    s = TEX.read_text(encoding="utf-8")
    assert "–" not in s and "—" not in s


def test_no_tex_dashes_or_todo():
    s = TEX.read_text(encoding="utf-8")
    assert "---" not in s and "--" not in s.replace("%--", "")
    assert "TODO" not in s and "FIXME" not in s
