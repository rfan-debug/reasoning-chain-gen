#!/usr/bin/env python3
"""Convert UCSC-VLAA/MedReason dataset to NeMo-RL training format.

MedReason is a large-scale medical reasoning dataset with 32,682 QA pairs,
each containing step-by-step chain-of-thought explanations grounded in
medical knowledge graphs.

This script converts the dataset into two NeMo-RL compatible formats:
  1. GRPO format  — JSONL with `input` (question) and `output` (answer) fields,
                    suitable for reinforcement learning with reward-based training.
  2. SFT format   — JSONL with `messages` (chat format) including the full
                    reasoning chain, suitable for supervised fine-tuning.

Usage:
    # Convert to GRPO format (default)
    python convert_medreason_to_nemorl.py --format grpo --output_dir ./output

    # Convert to SFT format
    python convert_medreason_to_nemorl.py --format sft --output_dir ./output

    # Convert both formats
    python convert_medreason_to_nemorl.py --format both --output_dir ./output

    # Use a local copy of the dataset
    python convert_medreason_to_nemorl.py --data_path /path/to/local/medreason

References:
    - MedReason: https://huggingface.co/datasets/UCSC-VLAA/MedReason
    - NeMo-RL:   https://github.com/NVIDIA-NeMo/RL
"""

import argparse
import json
import os
import random
from pathlib import Path

from datasets import load_dataset


SYSTEM_PROMPT = (
    "You are a medical expert. Answer the following medical question by "
    "reasoning step-by-step through the relevant medical knowledge. "
    "Provide your reasoning inside <think> tags, then give your final answer."
)

GRPO_SYSTEM_PROMPT = (
    "You are a medical expert. Answer the following medical question. "
    "Think step-by-step through the relevant medical knowledge before "
    "giving your final answer."
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert MedReason dataset to NeMo-RL training format."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="UCSC-VLAA/MedReason",
        help="HuggingFace dataset name or local path (default: UCSC-VLAA/MedReason)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="Directory to save converted data (default: ./output)",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["grpo", "sft", "both"],
        default="both",
        help="Output format: grpo, sft, or both (default: both)",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.05,
        help="Fraction of data to use for validation (default: 0.05)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/val split (default: 42)",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=None,
        help="Custom system prompt (default: built-in medical expert prompt)",
    )
    return parser.parse_args()


def load_medreason(data_path: str) -> list[dict]:
    """Load the MedReason dataset from HuggingFace or a local path."""
    print(f"Loading dataset from: {data_path}")
    if os.path.isfile(data_path):
        ext = Path(data_path).suffix.lower()
        if ext == ".jsonl":
            with open(data_path) as f:
                data = [json.loads(line) for line in f if line.strip()]
        elif ext == ".json":
            with open(data_path) as f:
                data = json.load(f)
                if isinstance(data, dict):
                    # Handle nested JSON (e.g., {"train": [...]})
                    for key in data:
                        if isinstance(data[key], list):
                            data = data[key]
                            break
        else:
            raise ValueError(f"Unsupported file format: {ext}")
    elif os.path.isdir(data_path):
        ds = load_dataset(data_path)
        split = list(ds.keys())[0]
        data = list(ds[split])
    else:
        ds = load_dataset(data_path)
        # Use first available split (typically 'train')
        split = list(ds.keys())[0]
        data = list(ds[split])
        print(f"  Loaded split '{split}' with {len(data)} examples")

    print(f"  Total examples: {len(data)}")
    return data


def format_question_with_options(example: dict) -> str:
    """Format a medical question with its multiple-choice options.

    Handles various option formats found in MedReason:
    - dict: {"A": "option text", "B": "option text", ...}
    - list: ["option text 1", "option text 2", ...]
    - string (pre-formatted)
    - None (open-ended question)
    """
    question = example.get("question", "").strip()
    options = example.get("options", None)

    if not options:
        return question

    if isinstance(options, dict):
        options_text = "\n".join(
            f"{key}. {value}" for key, value in sorted(options.items())
        )
    elif isinstance(options, list):
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        options_text = "\n".join(
            f"{labels[i]}. {opt}" for i, opt in enumerate(options)
        )
    elif isinstance(options, str):
        options_text = options
    else:
        return question

    return f"{question}\n\n{options_text}"


def convert_to_grpo(
    examples: list[dict],
    system_prompt: str,
) -> list[dict]:
    """Convert MedReason examples to NeMo-RL GRPO format.

    GRPO format uses `input` and `output` fields. The NeMo-RL ResponseDataset
    converts these to chat messages automatically:
        {"role": "user", "content": input_value}
        {"role": "assistant", "content": output_value}

    For GRPO training, the model generates its own reasoning — only the
    ground-truth answer is needed for reward computation.
    """
    converted = []
    for example in examples:
        question = format_question_with_options(example)
        answer = example.get("answer", "").strip()

        if not question or not answer:
            continue

        entry = {
            "input": question,
            "output": answer,
        }

        # Preserve metadata for custom reward functions
        if "id" in example:
            entry["id"] = example["id"]
        if "options" in example and example["options"]:
            entry["options"] = example["options"]

        converted.append(entry)

    return converted


def convert_to_sft(
    examples: list[dict],
    system_prompt: str,
) -> list[dict]:
    """Convert MedReason examples to NeMo-RL SFT chat format.

    SFT format uses `messages` with role/content pairs. The reasoning chain
    is included in the assistant's response using <think> tags, matching the
    format used by reasoning models (e.g., DeepSeek-R1, QwQ).
    """
    converted = []
    for example in examples:
        question = format_question_with_options(example)
        reasoning = example.get("reasoning", "").strip()
        answer = example.get("answer", "").strip()

        if not question or not answer:
            continue

        # Build assistant response with reasoning chain
        if reasoning:
            assistant_content = (
                f"<think>\n{reasoning}\n</think>\n\n{answer}"
            )
        else:
            assistant_content = answer

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
            {"role": "assistant", "content": assistant_content},
        ]

        entry = {"messages": messages}

        if "id" in example:
            entry["id"] = example["id"]

        converted.append(entry)

    return converted


def train_val_split(
    data: list[dict],
    val_ratio: float,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Split data into training and validation sets."""
    data = list(data)
    random.seed(seed)
    random.shuffle(data)

    val_size = int(len(data) * val_ratio)
    val_data = data[:val_size]
    train_data = data[val_size:]

    return train_data, val_data


def write_jsonl(data: list[dict], output_path: str) -> None:
    """Write data to a JSONL file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        for entry in data:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"  Wrote {len(data)} examples to {output_path}")


def print_example(data: list[dict], format_name: str) -> None:
    """Print a sample entry for verification."""
    if not data:
        return
    print(f"\n--- Sample {format_name} entry ---")
    print(json.dumps(data[0], indent=2, ensure_ascii=False)[:2000])
    print("---\n")


def main():
    args = parse_args()

    # Load dataset
    raw_data = load_medreason(args.data_path)

    # Split into train/val
    if args.val_ratio > 0:
        train_data, val_data = train_val_split(raw_data, args.val_ratio, args.seed)
        print(f"  Train: {len(train_data)}, Validation: {len(val_data)}")
    else:
        train_data = raw_data
        val_data = []

    sft_system_prompt = args.system_prompt or SYSTEM_PROMPT
    grpo_system_prompt = args.system_prompt or GRPO_SYSTEM_PROMPT

    # Convert and write GRPO format
    if args.format in ("grpo", "both"):
        print("\nConverting to GRPO format...")
        grpo_train = convert_to_grpo(train_data, grpo_system_prompt)
        write_jsonl(grpo_train, os.path.join(args.output_dir, "grpo", "train.jsonl"))
        print_example(grpo_train, "GRPO train")

        if val_data:
            grpo_val = convert_to_grpo(val_data, grpo_system_prompt)
            write_jsonl(grpo_val, os.path.join(args.output_dir, "grpo", "val.jsonl"))

    # Convert and write SFT format
    if args.format in ("sft", "both"):
        print("\nConverting to SFT format...")
        sft_train = convert_to_sft(train_data, sft_system_prompt)
        write_jsonl(sft_train, os.path.join(args.output_dir, "sft", "train.jsonl"))
        print_example(sft_train, "SFT train")

        if val_data:
            sft_val = convert_to_sft(val_data, sft_system_prompt)
            write_jsonl(sft_val, os.path.join(args.output_dir, "sft", "val.jsonl"))

    # Write NeMo-RL config snippets
    if args.format in ("grpo", "both"):
        write_nemorl_config(
            os.path.join(args.output_dir, "grpo", "nemorl_grpo_config.yaml"),
            train_path=os.path.join(args.output_dir, "grpo", "train.jsonl"),
            val_path=os.path.join(args.output_dir, "grpo", "val.jsonl") if val_data else None,
        )

    if args.format in ("sft", "both"):
        write_nemorl_config(
            os.path.join(args.output_dir, "sft", "nemorl_sft_config.yaml"),
            train_path=os.path.join(args.output_dir, "sft", "train.jsonl"),
            val_path=os.path.join(args.output_dir, "sft", "val.jsonl") if val_data else None,
            is_sft=True,
        )

    print("Done!")


def write_nemorl_config(
    config_path: str,
    train_path: str,
    val_path: str | None = None,
    is_sft: bool = False,
) -> None:
    """Write a NeMo-RL config snippet for the converted dataset."""
    os.makedirs(os.path.dirname(config_path), exist_ok=True)

    train_path = os.path.abspath(train_path)
    val_path = os.path.abspath(val_path) if val_path else None

    if is_sft:
        config = f"""# NeMo-RL SFT config snippet for MedReason
# Merge this into your main NeMo-RL config file.
#
# Usage:
#   uv run python examples/run_sft.py --config <your_config>.yaml
data:
  train:
    data_path: {train_path}
    input_key: input
    output_key: output
"""
        if val_path:
            config += f"""  validation:
    data_path: {val_path}
    input_key: input
    output_key: output
"""
        config += """  default:
    dataset_name: ResponseDataset
    processor: "sft_chat_data_processor"
"""
    else:
        config = f"""# NeMo-RL GRPO config snippet for MedReason
# Merge this into your main NeMo-RL config file.
#
# Usage:
#   uv run python examples/run_grpo.py --config <your_config>.yaml
data:
  train:
    data_path: {train_path}
    input_key: input
    output_key: output
    split_validation_size: 0.0
"""
        if val_path:
            config += f"""  validation:
    data_path: {val_path}
    input_key: input
    output_key: output
"""
        config += """  default:
    dataset_name: ResponseDataset
    processor: "math_hf_data_processor"
    env_name: "math"
    prompt_file: null
    system_prompt_file: null
"""

    with open(config_path, "w") as f:
        f.write(config)
    print(f"  Wrote NeMo-RL config snippet to {config_path}")


if __name__ == "__main__":
    main()
