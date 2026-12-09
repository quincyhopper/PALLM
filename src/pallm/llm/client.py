from openai import OpenAI
from pydantic import BaseModel

from pallm.schemas import GenerationRequest, GenerationResult


class LLMClient:
    """Class for communicating with an established server for LLM prompting.

    Responsible for:
        - Connecting to server's API.
        - Sending generation requests.
        - Returning generated text.
    """

    def __init__(self, base_url: str):
        self.client = OpenAI(base_url=base_url, api_key="local")

    def generate[T: BaseModel](self, request: GenerationRequest[T]) -> GenerationResult[T]:
        """Generate response from LLM.

        Args:
            request: GenerationRequest object containing all the parameters to send to the client.

        Returns:
            LLM's response packaged into a GenerationResult object.

        Raises:
            ValueError: if response is None.
        """
        response = self.client.responses.parse(
            model="local-model", instructions=request.instructions, input=request.input, text_format=request.format
        )
        if response.output_parsed is None:
            raise ValueError("Model returned no parsed output.")
        return GenerationResult(output=response.output_parsed)
