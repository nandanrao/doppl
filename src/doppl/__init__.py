"""doppl — LLM-based digital-twin survey simulation."""

from doppl._version import __version__
from doppl.personas import Persona, json_dump, text_qa
from doppl.questions.base import Question, QuestionBank
from doppl.simulator.core import Simulator

__all__ = [
    "Persona",
    "Question",
    "QuestionBank",
    "Simulator",
    "text_qa",
    "json_dump",
    "__version__",
]
