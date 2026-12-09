from dataclasses import dataclass

from pydantic import BaseModel


@dataclass(frozen=True)
class GenerationRequest[T: BaseModel]:
    """Dataclass containing all the parameters sent to the LLMClient for generation."""

    instructions: str
    input: str
    format: type[T]


@dataclass(frozen=True)
class GenerationResult[T: BaseModel]:
    """Dataclass packaging the output of LLMClient.generate()."""

    output: T
    # Can include other stuff here like input tokens, latency, etc


class ExpertFormat(BaseModel):
    """Format for an expert agent output.

    The format looks like:
        {
            "features": [
            "Explanation of feature 1...",
            "Explanation of feature 2...",
            ]
        }
    """

    features: list[str]


class ClassifierFormat(BaseModel):
    """Format for classification agent output.

    The format looks like:
        {
            "dialect": "British",
            "confidence: 4,
            "explanation": "Explanation of decision..."
        }
    """

    dialect: str
    confidence: int
    explanation: str
