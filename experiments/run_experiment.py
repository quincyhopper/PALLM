"""Unified experiment runner for L1 detection pipelines and single-expert ablations.

Supports four modes via `--mode`:
- `agentic` (default): Run NER redaction, selected expert agents, and the classifier
  agent on input essays, saving both `examples` and `features` for every expert.
- `direct`: Run NER redaction and the direct-prompting classifier on input essays.
- `all`: Run both `direct` and `agentic` in a single server session.
- `ablation`: Run single-expert ablation using pre-computed expert columns from
  `--input`, evaluating each selected expert individually and saving both `examples`
  and `features` in a tidy long-format CSV.
"""

import argparse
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
from pallm.schemas import ClassifierFormat, ExpertFormat, GenerationResult, PipelineResult

SEED = 42
PARALLEL_SLOTS = 8
DEFAULT_DATA = Path("data/ICNALE_WE_2.6/processed.csv")
DEFAULT_CONFIG = Path("src/pallm/resources/l1_detection.toml")
RESULTS_ROOT = Path("results")

FEATURES_SUFFIX = " (features)"
EXAMPLES_SUFFIX = " (examples)"
NON_EXPERT_SECTIONS = frozenset({"classifier", "direct-prompting"})
METADATA_COLS = ["filename", "module", "region", "task", "student_id", "cefr", "label"]


def load_icnale_sample(data_path: Path = DEFAULT_DATA, seed: int = SEED) -> pd.DataFrame:
    """Load the balanced 400-essay ICNALE sample and add the ground-truth label.

    Returns:
        DataFrame with 200 native and 200 non-native essays.
    """
    df = pd.read_csv(data_path)
    english_sample = df[(df["region"] == "ENS") & (df["cefr"] == "XX_1")]
    other_sample = df[df["region"] != "ENS"].groupby("region").sample(n=20, random_state=seed)
    sample = pd.concat([english_sample, other_sample], ignore_index=True)
    sample["label"] = sample["region"].map(lambda r: "native" if r == "ENS" else "non-native")
    return sample


def prepare_texts(df: pd.DataFrame) -> list[str]:
    """Return redacted essay texts, running NER only if `redacted_text` is not present.

    Returns:
        List of redacted essay strings.

    Raises:
        KeyError: If neither `redacted_text` nor `text` is present in `df`.
    """
    if "redacted_text" not in df.columns:
        if "text" not in df.columns:
            raise KeyError("Input CSV must contain a 'text' or 'redacted_text' column.")
        ner = NER()
        df["redacted_text"] = ner.run_batch(df["text"].tolist())
    return df["redacted_text"].tolist()


def parse_json_list(raw: object) -> list[str]:
    """Parse a JSON-encoded list of strings from a CSV cell.

    Returns:
        List of strings (empty if the cell is missing).

    Raises:
        ValueError: If the parsed JSON value is not a list.
    """
    if pd.isna(raw):
        return []
    if isinstance(raw, list):
        return [str(item) for item in raw]
    parsed = json.loads(str(raw))
    if not isinstance(parsed, list):
        raise ValueError(f"Expected JSON list, got {type(parsed).__name__}")
    return [str(item) for item in parsed]


def extract_expert_names(df: pd.DataFrame) -> list[str]:
    """Return all expert names that have a pre-computed features column in `df`.

    Returns:
        List of expert names in column order.
    """
    return [col.removesuffix(FEATURES_SUFFIX) for col in df.columns if col.endswith(FEATURES_SUFFIX)]


def resolve_config_experts(config: dict[str, dict[str, str]], requested: list[str] | None) -> list[str]:
    """Resolve requested expert identifiers to TOML section keys in `config`.

    Accepts either TOML section keys (e.g. `determiners`) or expert display names
    (e.g. `Expert on determiners and articles`).

    Returns:
        Ordered list of TOML section keys for the selected experts.

    Raises:
        ValueError: If no experts are defined or an unknown expert is requested.
    """
    available_keys = [key for key in config if key not in NON_EXPERT_SECTIONS]
    if not available_keys:
        raise ValueError("No expert sections found in config.")

    if requested is None:
        return available_keys

    display_to_key = {config[key]["name"]: key for key in available_keys if "name" in config[key]}
    resolved: list[str] = []
    unknown: list[str] = []
    for item in requested:
        if item in available_keys:
            resolved.append(item)
        elif item in display_to_key:
            resolved.append(display_to_key[item])
        else:
            unknown.append(item)

    if unknown:
        raise ValueError(f"Unknown expert(s): {unknown}. Available: {available_keys}")
    return resolved


def resolve_ablation_experts(
    df: pd.DataFrame,
    config: dict[str, dict[str, str]],
    requested: list[str] | None,
) -> list[str]:
    """Resolve requested expert identifiers to column prefixes present in `df`.

    Accepts either column prefixes (e.g. `Expert on determiners and articles`) or
    short TOML section keys from `config` (e.g. `determiners`).

    Returns:
        Ordered list of expert column prefixes to evaluate.

    Raises:
        ValueError: If no feature columns exist or an unknown expert is requested.
    """
    available = extract_expert_names(df)
    if not available:
        raise ValueError(f"No '{FEATURES_SUFFIX}' columns found in input CSV.")

    if requested is None:
        return available

    key_to_display = {
        key: section["name"]
        for key, section in config.items()
        if key not in NON_EXPERT_SECTIONS and "name" in section
    }
    resolved: list[str] = []
    unknown: list[str] = []
    for item in requested:
        if item in available:
            resolved.append(item)
        elif item in key_to_display and key_to_display[item] in available:
            resolved.append(key_to_display[item])
        else:
            unknown.append(item)

    if unknown:
        raise ValueError(f"Unknown expert(s): {unknown}. Available: {available}")
    return resolved


def format_single_expert_markdown(expert_name: str, features: list[str]) -> str:
    """Format a single expert's features using the same markdown layout as `Pipeline`.

    Returns:
        Markdown string containing the expert header and bulleted features.
    """
    bullets = "\n".join(f"- {f}" for f in features)
    return f"### {expert_name.capitalize()}\n{bullets}"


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


def save_pipeline_results(df: pd.DataFrame, results: list[PipelineResult], output_path: Path) -> None:
    """Combine dataset metadata with flattened PipelineResult fields (including examples) and write to CSV."""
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


def build_ablation_rows(
    df: pd.DataFrame,
    expert_name: str,
    examples_list: list[list[str]],
    features_list: list[list[str]],
    classifier_results: list[GenerationResult[ClassifierFormat]],
) -> pd.DataFrame:
    """Combine essay metadata with single-expert examples, features, and classifier outputs.

    Returns:
        DataFrame with metadata, expert examples/features, and classifier predictions.
    """
    meta_cols = [col for col in METADATA_COLS if col in df.columns]
    meta_df = df[meta_cols].reset_index(drop=True)

    rows: list[dict[str, object]] = []
    for examples, features, result in zip(examples_list, features_list, classifier_results, strict=True):
        rows.append(
            {
                "expert": expert_name,
                "n_features": len(features),
                "examples": json.dumps(examples, ensure_ascii=False),
                "features": json.dumps(features, ensure_ascii=False),
                "prediction": result.output.prediction,
                "confidence": result.output.confidence,
                "explanation": result.output.explanation,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
            }
        )

    return pd.concat([meta_df, pd.DataFrame(rows)], axis=1)


def run_single_expert_ablation(
    classifier: Agent[ClassifierFormat],
    df: pd.DataFrame,
    expert_name: str,
    max_workers: int = PARALLEL_SLOTS,
) -> pd.DataFrame:
    """Run the classifier using only one expert's pre-computed features across all rows.

    Preserves the expert's verbatim `examples` alongside `features` in the output.

    Returns:
        DataFrame of single-expert ablation results for `expert_name`.

    Raises:
        KeyError: If the expected features column is missing from `df`.
    """
    feature_col = f"{expert_name}{FEATURES_SUFFIX}"
    if feature_col not in df.columns:
        raise KeyError(f"Missing feature column for expert: {feature_col!r}")

    example_col = f"{expert_name}{EXAMPLES_SUFFIX}"
    features_list = [parse_json_list(raw) for raw in df[feature_col]]
    if example_col in df.columns:
        examples_list = [parse_json_list(raw) for raw in df[example_col]]
    else:
        examples_list = [[] for _ in range(len(df))]

    prompts = [format_single_expert_markdown(expert_name, features) for features in features_list]
    classifier_results = classifier.run_batch(prompts, max_workers=max_workers, label=expert_name)

    return build_ablation_rows(df, expert_name, examples_list, features_list, classifier_results)


def find_model_path() -> Path:
    """Locate the local Qwen4-35B-A3B Q4_K_M GGUF weights under `HF_HOME`.

    Returns:
        Path to the first matching GGUF model file.

    Raises:
        FileNotFoundError: If no matching model file is found.
    """
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    matches = sorted(
        p
        for p in (hf_home / "hub").glob("models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/**/*Q4_K_M*.gguf")
        if "MTP" not in p.parts and not p.name.startswith(("dflash", "mmproj"))
    )
    if not matches:
        raise FileNotFoundError(f"Model not found under {hf_home / 'hub'}")
    return matches[0]


def build_server_args(max_workers: int) -> list[str]:
    """Build standard llama-server CLI arguments.

    Returns:
        List of CLI arguments passed to `LlamaServer`.
    """
    extra_args = [
        "--reasoning",
        "off",
        "--parallel",
        str(max_workers),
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
    return extra_args


def resolve_output_path(output: Path | None, default_dir: Path, filename: str) -> Path:
    """Resolve an output CSV path from an optional file or directory path.

    Returns:
        Resolved CSV file path.
    """
    if output is None:
        return default_dir / filename
    if output.suffix == ".csv":
        return output
    return output / filename


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the unified experiment runner.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(description="Run L1 detection experiments or single-expert ablations.")
    parser.add_argument(
        "--mode",
        choices=("agentic", "ablation", "direct", "all"),
        default="agentic",
        help="Experiment mode to run (default: agentic).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input CSV path. Required for ablation (pre-computed agentic_decomposition.csv); "
        "optional for other modes (defaults to the 400-essay ICNALE sample).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path or directory. Defaults to ablation.csv next to --input in ablation mode, "
        "or a timestamped directory under results/ otherwise.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to the TOML agent configuration file.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=PARALLEL_SLOTS,
        help="Number of concurrent requests sent to llama-server.",
    )
    parser.add_argument(
        "--experts",
        nargs="+",
        default=None,
        help="Optional subset of expert names to use (defaults to all available experts).",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the configured experiment and save results to CSV.

    Raises:
        ValueError: If required arguments are missing or invalid for the selected mode.
    """
    args = parse_args()
    mode: str = args.mode
    max_workers: int = args.max_workers

    with open(args.config, "rb") as f:
        config = tomllib.load(f)

    if mode == "ablation":
        if args.input is None:
            raise ValueError("--input is required when --mode is 'ablation'.")
        df = pd.read_csv(args.input)
        expert_names = resolve_ablation_experts(df, config, args.experts)
        output_path = resolve_output_path(args.output, args.input.parent, "ablation.csv")

        model_path = find_model_path()
        print(f"Mode: ablation | Input CSV: {args.input} ({len(df)} rows)", flush=True)
        print(f"Output CSV: {output_path}", flush=True)
        print(f"Experts ({len(expert_names)}): {expert_names}", flush=True)
        print(f"Using model: {model_path}", flush=True)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        ablation_frames: list[pd.DataFrame] = []

        with LlamaServer(
            model_path=model_path,
            port=find_free_port(),
            startup_timeout=600.0,
            extra_args=build_server_args(max_workers),
        ) as server:
            client = LLMClient(base_url=server.api_url)
            classifier = Agent.from_config(config=config["classifier"], output_format=ClassifierFormat, client=client)

            for expert_name in expert_names:
                expert_df = run_single_expert_ablation(
                    classifier=classifier,
                    df=df,
                    expert_name=expert_name,
                    max_workers=max_workers,
                )
                ablation_frames.append(expert_df)
                pd.concat(ablation_frames, ignore_index=True).to_csv(output_path, index=False)
                print(f"Saved progress after '{expert_name}' to {output_path}", flush=True)
        return

    run_timestamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H%M%S")
    default_dir = RESULTS_ROOT / f"experiment_{run_timestamp}"

    if mode == "all" and args.output is not None and args.output.suffix == ".csv":
        raise ValueError("--output must be a directory (not a .csv file) when --mode is 'all'.")

    expert_keys = resolve_config_experts(config, args.experts) if mode in ("agentic", "all") else []
    model_path = find_model_path()

    df = load_icnale_sample(args.input or DEFAULT_DATA)
    texts = prepare_texts(df)

    print(f"Mode: {mode} | Rows: {len(df)}", flush=True)
    if expert_keys:
        print(f"Experts ({len(expert_keys)}): {expert_keys}", flush=True)
    print(f"Using model: {model_path}", flush=True)

    with LlamaServer(
        model_path=model_path,
        port=find_free_port(),
        startup_timeout=600.0,
        extra_args=build_server_args(max_workers),
    ) as server:
        client = LLMClient(base_url=server.api_url)

        if mode in ("direct", "all"):
            direct_output = resolve_output_path(args.output, default_dir, "direct_prompting.csv")
            direct_classifier = Agent.from_config(
                config=config["direct-prompting"], output_format=ClassifierFormat, client=client
            )
            direct_results = run_direct(direct_classifier, texts, max_workers=max_workers)
            save_pipeline_results(df, direct_results, direct_output)
            print(f"Saved direct prompting results to {direct_output}", flush=True)

        if mode in ("agentic", "all"):
            agentic_output = resolve_output_path(args.output, default_dir, "agentic_decomposition.csv")
            experts = [
                Agent.from_config(config=config[key], output_format=ExpertFormat, client=client)
                for key in expert_keys
            ]
            classifier = Agent.from_config(config=config["classifier"], output_format=ClassifierFormat, client=client)
            pipeline = Pipeline(experts=experts, classifier=classifier)
            agentic_results = pipeline.run_batch(texts, max_workers=max_workers)
            save_pipeline_results(df, agentic_results, agentic_output)
            print(f"Saved agentic decomposition results to {agentic_output}", flush=True)


if __name__ == "__main__":
    main()
