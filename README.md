# reasoning-chain-gen

Convert [UCSC-VLAA/MedReason](https://huggingface.co/datasets/UCSC-VLAA/MedReason) medical reasoning data for [NeMo-RL](https://github.com/NVIDIA-NeMo/RL) training.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Convert to both GRPO and SFT formats
python convert_medreason_to_nemorl.py --format both --output_dir ./output

# GRPO only (for reinforcement learning)
python convert_medreason_to_nemorl.py --format grpo --output_dir ./output

# SFT only (for supervised fine-tuning)
python convert_medreason_to_nemorl.py --format sft --output_dir ./output

# Use a local dataset file
python convert_medreason_to_nemorl.py --data_path /path/to/medreason.jsonl --output_dir ./output
```

## Output Formats

### GRPO (Reinforcement Learning)

JSONL with `input`/`output` fields for reward-based training:

```json
{"input": "A 45-year-old patient presents with...\n\nA. Diagnosis 1\nB. Diagnosis 2\nC. Diagnosis 3\nD. Diagnosis 4", "output": "B"}
```

### SFT (Supervised Fine-Tuning)

JSONL with chat `messages` including the full reasoning chain:

```json
{"messages": [{"role": "system", "content": "You are a medical expert..."}, {"role": "user", "content": "A 45-year-old patient..."}, {"role": "assistant", "content": "<think>\nStep-by-step reasoning...\n</think>\n\nB"}]}
```

Both formats include NeMo-RL config snippets in the output directory.