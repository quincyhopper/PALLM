from openai import OpenAI
from pydantic import BaseModel

from pallm.schemas import GenerationResult


class LLMClient:
    """Class for communicating with an established server for LLM prompting."""

    def __init__(self, model: str = "local-model", base_url: str | None = None, api_key: str | None = "local") -> None:
        """Initialise OpenAI client.

        Args:
            model: name of model. For local inference, use `"local-model"`.
            base_url: URL of API server. For local inference, this is given by llama-server.
            api_key: auth credentials for API server. For local inference, use `"local"`.
        """
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def generate[T: BaseModel](self, instructions: str, input: str, output_format: type[T]) -> GenerationResult[T]:
        """Generate response from LLM.

        Args:
            instructions: System message included in context.
            input: text used to prompt LLM.
            output_format: specified output format.

        Returns:
            LLM's response packaged into a GenerationResult object.

        Raises:
            ValueError: if response is None.
        """
        response = self.client.chat.completions.parse(
            model=self.model,
            messages=[{"role": "system", "content": instructions}, {"role": "user", "content": input}],
            response_format=output_format,
        )
        parsed = response.choices[0].message.parsed
        if parsed is None:
            raise ValueError("Model returned no parsed output.")
        return GenerationResult(
            output=parsed,
            input_tokens=response.usage.prompt_tokens if response.usage else None,
            output_tokens=response.usage.completion_tokens if response.usage else None,
        )
