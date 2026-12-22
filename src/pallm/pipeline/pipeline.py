from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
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

    def run_batch(
        self,
        texts: Sequence[str],
        max_workers: int = 8,
        label: str | None = None,
    ) -> list[GenerationResult[T]]:
        """Run this agent concurrently across a batch of texts while preserving order.

        Args:
            texts: sequence of texts to be analysed.
            max_workers: maximum number of concurrent requests in flight.
            label: optional progress label; defaults to the agent's name.

        Returns:
            List of GenerationResult objects in the exact order of `texts`.
        """
        total = len(texts)
        if total == 0:
            return []

        results: list[GenerationResult[T] | None] = [None] * total
        completed = 0
        tag = label or self.name

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {executor.submit(self.run, text): idx for idx, text in enumerate(texts)}
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()
                completed += 1
                print(f"[{tag}] {completed}/{total}", flush=True)

        return [r for r in results if r is not None]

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

    def run_batch(self, texts: Sequence[str], max_workers: int = 8) -> list[PipelineResult]:
        """Execute the agentic pipeline stage-by-stage across a batch of texts.

        Runs each expert across all texts before advancing to the next expert so
        the server retains one system prompt in KV cache per stage, then runs
        the classifier across all combined expert markdown reports.

        Args:
            texts: sequence of texts to be classified.
            max_workers: maximum number of concurrent requests per stage.

        Returns:
            List of PipelineResult objects in the exact order of `texts`.
        """
        per_expert_batches: dict[str, list[GenerationResult[ExpertFormat]]] = {
            expert.name: expert.run_batch(texts, max_workers=max_workers) for expert in self.experts
        }

        per_text_experts: list[dict[str, GenerationResult[ExpertFormat]]] = [
            {expert.name: per_expert_batches[expert.name][i] for expert in self.experts} for i in range(len(texts))
        ]
        combined_prompts = [self._expert_output_to_markdown(outputs) for outputs in per_text_experts]
        classifier_results = self.classifier.run_batch(combined_prompts, max_workers=max_workers)

        return [
            PipelineResult(
                input_text=text,
                expert_results=expert_outputs,
                classifier_result=classifier_result,
            )
            for text, expert_outputs, classifier_result in zip(texts, per_text_experts, classifier_results, strict=True)
        ]
