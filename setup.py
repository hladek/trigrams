"""Setuptools configuration for installing Trigrams with pip."""

from pathlib import Path

from setuptools import setup


ROOT = Path(__file__).parent


setup(
    name="trigrams",
    version="0.1.0",
    description="An in-memory trigram language model and evaluation CLI",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    py_modules=["main", "trigram_lm"],
    python_requires=">=3.12",
    install_requires=["tokenizers>=0.23.1"],
    entry_points={"console_scripts": ["trigrams=main:main"]},
)
