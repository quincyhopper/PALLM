from typing import Self

from pydantic import BaseModel

from pallm.llm.client import LLMClient
from pallm.schemas import ClassifierFormat, ExpertFormat, GenerationResult, PipelineResult


class Agent[T: BaseModel]:
    """Class for an individual agent (expert or classifier)."""

    def __init__(self, name: str, instructions: str, output_format: type[T], client: LLMClient) -> None:
        self.name = name
        self.instructions = instructions
        self.output_format = output_format
        self.client = client

    def run(self, text: str) -> GenerationResult[T]:
        """Create generation request payload, send to LLMClient, and return parsed response.

        Args:
            text (str): text to be analysed.

        Returns:
            A GenerationResponse object containing the agent's output.
        """
        return self.client.generate(self.instructions, text, self.output_format)

    @classmethod
    def from_config(
        cls,
        config: dict[str, str],
        output_format: type[T],
        client: LLMClient,
    ) -> Self:
        """Create an Agent instance from a configuration dictionary.

        Args:
            config: dictionary containing 'name' and 'instructions' keys.
            output_format: Pydantic model class defining the expected output schema.
            client: LLMClient instance used for generation.

        Returns:
            An initialised Agent instance.

        Raises:
            ValueError: if required keys are missing from config.
        """
        missing = [k for k in ("name", "instructions") if k not in config]
        if missing:
            raise ValueError(f"Agent config is missing required keys: {', '.join(missing)}")

        return cls(
            name=config["name"],
            instructions=config["instructions"],
            output_format=output_format,
            client=client,
        )


class Pipeline:
    """Class for orchestrating the interaction between experts and the classifier."""

    def __init__(self, experts: list[Agent[ExpertFormat]], classifier: Agent[ClassifierFormat]) -> None:
        self.experts = experts
        self.classifier = classifier

    def _expert_output_to_markdown(self, outputs: dict[str, GenerationResult[ExpertFormat]]) -> str:
        """Join all expert outputs into markdown.

        Args:
            outputs: dictionary of agent names and their outputs.

        Returns:
            Markdown of all experts' outputs.
        """
        sections = []
        for agent_name, result in outputs.items():
            bullets = "\n".join(f"- {f}" for f in result.output.features)
            sections.append(f"### {agent_name.capitalize()}\n{bullets}")
        return "\n\n".join(sections)

    def run(self, text: str) -> PipelineResult:
        """Execute the agentic pipeline to obtain a prediction.

        Args:
            text (str): the text to be classified.

        Returns:
            PipelineResult object.
        """
        expert_results = {expert.name: expert.run(text) for expert in self.experts}
        combined = self._expert_output_to_markdown(expert_results)
        classifier_result = self.classifier.run(combined)

        return PipelineResult(input_text=text, expert_results=expert_results, classifier_result=classifier_result)
