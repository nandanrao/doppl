"""Persona dataclass.

The lingua franca between the user and the simulator. Construct directly
when the persona text is pre-formatted, or use one of the formatter functions
(`doppl.text_qa`, `doppl.json_dump`) to build a list of personas from a
DataFrame.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class Persona:
    id: str
    text: str
