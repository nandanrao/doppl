"""Personas: the input side of doppl.

`Persona` is the interface dataclass. `text_qa` and `json_dump` are
formatter functions that produce `list[Persona]` from a DataFrame.
"""
from doppl.personas.base import Persona
from doppl.personas.formatters import json_dump, text_qa

__all__ = ["Persona", "text_qa", "json_dump"]
