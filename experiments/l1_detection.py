import json
import os
import tomllib
from datetime import datetime
from pathlib import Path

import pandas as pd

from pallm.llm.client import LLMClient
from pallm.llm.server import LlamaServer, find_free_port
from pallm.pipeline.pipeline import Agent, Pipeline
from pallm.preprocessing import NER
from pallm.schemas import ClassifierFormat, ExpertFormat, PipelineResult

SEED = 42
PARALLEL_SLOTS = 8
RESULTS_ROOT = Path("results")


def load_data() -> pd.DataFrame:
    """Load the balanced 400-essay ICNALE sample and add the ground-truth label.

    Returns:
        DataFrame with 200 native and 200 non-native essays.
    """
    df = pd.read_csv("data/ICNALE_WE_2.6/processed.csv")

    english_sample = df[(df["region"] == "ENS") & (df["cefr"] == "XX_1")]

    other_sample = df[df["region"] != "ENS"].groupby("region").sample(n=20, random_state=SEED)

    sample = pd.concat([english_sample, other_sample], ignore_index=True)
    sample["label"] = sample["region"].map(lambda r: "native" if r == "ENS" else "non-native")
    return sample


def run_direct(
    classifier: Agent[ClassifierFormat],
    texts: list[str],
    max_workers: int = PARALLEL_SLOTS,
) -> list[PipelineResult]:
    """Run the direct-prompting classifier concurrently and wrap outputs in PipelineResult.

    Returns:
        List of PipelineResult objects with empty expert_results.
    """
    classifier_results = classifier.run_batch(texts, max_workers=max_workers, label="direct")
    return [
        PipelineResult(input_text=text, expert_results={}, classifier_result=result)
        for text, result in zip(texts, classifier_results, strict=True)
    ]


def run_agentic(
    pipeline: Pipeline,
    texts: list[str],
    max_workers: int = PARALLEL_SLOTS,
) -> list[PipelineResult]:
    """Run the full expert-and-classifier pipeline stage-by-stage across all texts.

    Returns:
        List of PipelineResult objects containing expert and classifier outputs.
    """
    return pipeline.run_batch(texts, max_workers=max_workers)


def save_results(df: pd.DataFrame, results: list[PipelineResult], output_path: Path) -> None:
    """Combine dataset metadata with flattened PipelineResult fields and write to CSV."""
    rows: list[dict[str, object]] = []
    for result in results:
        row: dict[str, object] = {
            "prediction": result.prediction.prediction,
            "confidence": result.prediction.confidence,
            "explanation": result.prediction.explanation,
            "total_input_tokens": result.total_input_tokens,
            "total_output_tokens": result.total_output_tokens,
        }
        for expert_name, expert_result in result.expert_results.items():
            row[f"{expert_name} (examples)"] = json.dumps(expert_result.output.examples, ensure_ascii=False)
            row[f"{expert_name} (features)"] = json.dumps(expert_result.output.features, ensure_ascii=False)
        rows.append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out_df.to_csv(output_path, index=False)


if __name__ == "__main__":
    run_timestamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H%M%S")
    output_dir = RESULTS_ROOT / f"l1_detection_{run_timestamp}"
    print(f"Output directory: {output_dir}", flush=True)

    with open("src/pallm/resources/l1_detection.toml", "rb") as f:
        config = tomllib.load(f)

    # Load model
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    matches = sorted(
        p
        for p in (hf_home / "hub").glob("models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/**/*Q4_K_M*.gguf")
        if "MTP" not in p.parts and not p.name.startswith(("dflash", "mmproj"))
    )
    if not matches:
        raise FileNotFoundError(f"Model not found under {hf_home / 'hub'}")
    model_path = matches[0]
    print(f"Using model: {model_path}", flush=True)

    df = load_data()
    ner = NER()
    df["redacted_text"] = ner.run_batch(df["text"].tolist())
    texts = df["redacted_text"].tolist()

    extra_args = [
        "--reasoning",
        "off",
        "--parallel",
        str(PARALLEL_SLOTS),
        "--kv-unified",
        "--ctx-size",
        "32768",
        "--flash-attn",
        "on",
        "--cont-batching",
        "--lazy-mode",
        "off",
        "--load-mode",
        "none",
    ]
    if hasattr(os, "sched_getaffinity"):
        extra_args.extend(["--threads", str(len(os.sched_getaffinity(0)))])

    with LlamaServer(
        model_path=model_path,
        port=find_free_port(),
        startup_timeout=600.0,
        extra_args=extra_args,
    ) as server:
        client = LLMClient(base_url=server.api_url)

        # Direct prompting approach
        direct_classifier = Agent.from_config(
            config=config["direct-prompting"], output_format=ClassifierFormat, client=client
        )
        direct_results = run_direct(direct_classifier, texts)
        save_results(df, direct_results, output_dir / "direct_prompting.csv")

        # Agentic decomposition approach
        experts = [
            Agent.from_config(config=config[name], output_format=ExpertFormat, client=client)
            for name in config.keys()
            if name not in ("classifier", "direct-prompting")
        ]
        classifier = Agent.from_config(config=config["classifier"], output_format=ClassifierFormat, client=client)
        pipeline = Pipeline(experts=experts, classifier=classifier)

        agentic_results = run_agentic(pipeline, texts)
        save_results(df, agentic_results, output_dir / "agentic_decomposition.csv")
