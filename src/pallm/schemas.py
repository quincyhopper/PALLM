from pydantic import BaseModel


class GenerationResult[T: BaseModel](BaseModel):
    """Class for packaging the output of LLMClient.generate()."""

    output: T
    input_tokens: int | None = None
    output_tokens: int | None = None


class PipelineResult(BaseModel):
    """Class for packaging the output of the entire pipeline. This makes it easier to save intermediate stages."""

    input_text: str
    expert_results: dict[str, GenerationResult[ExpertFormat]]
    classifier_result: GenerationResult[ClassifierFormat]

    @property
    def prediction(self) -> ClassifierFormat:
        """Output of classifier agent."""
        return self.classifier_result.output

    @property
    def total_input_tokens(self) -> int:
        """Total number of input tokens across all agents."""
        all_results = [*self.expert_results.values(), self.classifier_result]
        return sum(r.input_tokens or 0 for r in all_results)

    @property
    def total_output_tokens(self) -> int:
        """Total number of output tokens across all agents."""
        all_results = [*self.expert_results.values(), self.classifier_result]
        return sum(r.output_tokens or 0 for r in all_results)


class ExpertFormat(BaseModel):
    """Format for an expert agent output.

    The format looks like:
        {
            "reasoning": "Brief check of candidate spans...",
            "examples": [
                "Verbatim span from text..."
            ],
            "features": [
                "Delexicalized description of feature..."
            ]
        }
    """

    reasoning: str
    examples: list[str]
    features: list[str]


class ClassifierFormat(BaseModel):
    """Format for classification agent output.

    The format looks like:
        {
            "explanation": "Explanation of decision...",
            "prediction": "non-native",
            "confidence": 4
        }
    """

    explanation: str
    prediction: str
    confidence: int | None
