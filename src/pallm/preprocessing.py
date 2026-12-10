from collections.abc import Iterable

import spacy
from spacy.cli import download
from spacy.language import Language
from spacy.tokens import Doc
from spacy.util import is_package

DEFAULT_REDACTED_LABELS = frozenset(
    {
        "PERSON",  # People, including fictional
        "GPE",  # Countries, cities, states
        "LOC",  # Non-GPE locations, mountain ranges, bodies of water
        "FAC",  # Buildings, airports, highways, bridges, etc.
        "ORG",  # Companies, agencies, institutions, etc.
        "NORP",  # Nationalities or religious or political groups
        "EVENT",  # Named hurricanes, battles, wars, sports events, etc.
    }
)


class NER:
    """Class for Named Entity Redaction."""

    def __init__(
        self,
        model: str = "en_core_web_sm",
        labels: Iterable[str] = DEFAULT_REDACTED_LABELS,
    ) -> None:
        self.model = model
        self.labels = frozenset(labels)
        self.nlp = self._load_model(model)

    def _load_model(self, model: str) -> Language:
        """Load the spaCy model, downloading it first if not installed.

        Returns:
            The spaCy nlp pipeline.
        """
        if not is_package(model):
            download(model)
        return spacy.load(model, exclude=["tagger", "parser", "attribute_ruler", "lemmatizer"])

    def _redact_doc(self, doc: Doc) -> str:
        cpy = doc.text
        for ent in reversed(doc.ents):
            if ent.label_ in self.labels:
                cpy = cpy[: ent.start_char] + "[REDACTED]" + cpy[ent.end_char :]

        return cpy

    def run(self, text: str) -> str:
        """Redact named entities from a single text.

        Returns:
            Original string with named entities replaced by [REDACTED].
        """
        return self._redact_doc(self.nlp(text))

    def run_batch(self, texts: Iterable[str], batch_size: int = 64) -> list[str]:
        """Redact named entities from multiple texts (more efficient for batches).

        Returns:
            List of original strings with named entities replaced by [REDACTED].
        """
        return [self._redact_doc(doc) for doc in self.nlp.pipe(texts, batch_size=batch_size)]
