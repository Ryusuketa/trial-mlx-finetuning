from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from datasets import load_dataset

from mlx_lm.tuner.datasets import CacheDataset, ChatDataset
from mlx_lm.tuner.trainer import TrainingArgs, evaluate, train
from mlx_lm.tuner.utils import linear_to_lora_layers, print_trainable_parameters
from mlx_lm.utils import load as load_model, save_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune an MLX language model on the izumi-lab instruction dataset."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="./models/gpt-oss-20b-mlx",
        help="Path to the base model directory or Hugging Face repo id.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="izumi-lab/llm-japanese-dataset",
        help="Hugging Face dataset identifier to fine-tune on.",
    )
    parser.add_argument(
        "--train-split",
        type=str,
        default="train[:95%]",
        help="Dataset split to use for training.",
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        default="train[-5%:]",
        help="Dataset split to use for validation. Leave empty to disable eval.",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default="あなたは役に立つAIアシスタントです。",
        help="System message injected at the start of each conversation.",
    )
    parser.add_argument(
        "--instruction-key",
        type=str,
        default="instruction",
        help="Key in the dataset that stores the instruction.",
    )
    parser.add_argument(
        "--input-key",
        type=str,
        default="input",
        help="Key that stores an optional additional user input.",
    )
    parser.add_argument(
        "--output-key",
        type=str,
        default="output",
        help="Key that stores the target assistant response.",
    )
    parser.add_argument(
        "--limit-train",
        type=int,
        default=None,
        help="Optional limit on the number of training samples (useful for smoke tests).",
    )
    parser.add_argument(
        "--limit-eval",
        type=int,
        default=None,
        help="Optional limit on the number of validation samples.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/lora",
        help="Directory where adapter weights and configs are stored.",
    )
    parser.add_argument(
        "--finetune-mode",
        type=str,
        choices=("lora", "full"),
        default="lora",
        help="Fine-tuning strategy: 'lora' for adapter training, 'full' to unfreeze transformer blocks.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Mini-batch size.",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=200,
        help="Number of optimizer steps.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Learning rate for the Adam optimizer.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=1024,
        help="Maximum sequence length (tokens longer than this are truncated).",
    )
    parser.add_argument(
        "--steps-per-report",
        type=int,
        default=10,
        help="Frequency (in steps) for logging training metrics.",
    )
    parser.add_argument(
        "--steps-per-eval",
        type=int,
        default=50,
        help="Frequency (in steps) for running validation.",
    )
    parser.add_argument(
        "--steps-per-save",
        type=int,
        default=100,
        help="Frequency (in steps) for writing adapter checkpoints.",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=-1,
        help="Number of transformer blocks (from the top) to train. Applies to LoRA injection and partial full fine-tuning. Use -1 for all.",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=16,
        help="LoRA rank.",
    )
    parser.add_argument(
        "--lora-alpha",
        type=float,
        default=32.0,
        help="LoRA scaling factor (alpha).",
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.05,
        help="LoRA dropout probability.",
    )
    parser.add_argument(
        "--mask-prompt",
        action="store_true",
        help="Exclude the prompt tokens from the loss calculation.",
    )
    parser.add_argument(
        "--resume-adapter",
        type=str,
        default=None,
        help="Optional path to previously trained adapter weights to resume from.",
    )
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable gradient checkpointing to reduce memory usage.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for NumPy and MLX.",
    )
    parser.add_argument(
        "--skip-final-eval",
        action="store_true",
        help="Skip the final validation pass after training.",
    )
    return parser.parse_args()


def format_messages(
    example: Dict[str, str],
    system_prompt: Optional[str],
    instruction_key: str,
    input_key: Optional[str],
    output_key: str,
) -> Optional[List[Dict[str, str]]]:
    instruction = example.get(instruction_key)
    target = example.get(output_key)
    if instruction is None or target is None:
        return None

    user_segments: List[str] = [instruction.strip()]
    if input_key:
        input_value = example.get(input_key)
        if input_value:
            user_segments.append(str(input_value).strip())

    user_content = "\n".join(s for s in user_segments if s)

    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_content})
    messages.append({"role": "assistant", "content": str(target).strip()})
    return messages


def build_chat_dataset(
    dataset_name: str,
    split: str,
    tokenizer,
    *,
    system_prompt: Optional[str],
    instruction_key: str,
    input_key: Optional[str],
    output_key: str,
    mask_prompt: bool,
    sample_limit: Optional[int],
) -> ChatDataset:
    hf_dataset = load_dataset(dataset_name, split=split)
    if sample_limit is not None:
        limit = min(sample_limit, len(hf_dataset))
        hf_dataset = hf_dataset.select(range(limit))

    records: List[Dict[str, List[Dict[str, str]]]] = []
    skipped = 0

    for example in hf_dataset:
        messages = format_messages(
            example,
            system_prompt=system_prompt,
            instruction_key=instruction_key,
            input_key=input_key,
            output_key=output_key,
        )
        if messages is None:
            skipped += 1
            continue
        records.append({"messages": messages})

    if not records:
        raise ValueError(
            f"No usable samples found in split '{split}'. "
            "Check the key arguments for the dataset."
        )

    if skipped:
        print(f"[WARN] Skipped {skipped} malformed samples from split '{split}'.")

    return ChatDataset(records, tokenizer, mask_prompt=mask_prompt)


def prepare_datasets(args, tokenizer):
    print(f"Loading dataset '{args.dataset_name}'...")
    train_dataset = build_chat_dataset(
        dataset_name=args.dataset_name,
        split=args.train_split,
        tokenizer=tokenizer,
        system_prompt=args.system_prompt,
        instruction_key=args.instruction_key,
        input_key=args.input_key,
        output_key=args.output_key,
        mask_prompt=args.mask_prompt,
        sample_limit=args.limit_train,
    )
    print(f"Train samples: {len(train_dataset)}")

    if args.eval_split:
        eval_dataset = build_chat_dataset(
            dataset_name=args.dataset_name,
            split=args.eval_split,
            tokenizer=tokenizer,
            system_prompt=args.system_prompt,
            instruction_key=args.instruction_key,
            input_key=args.input_key,
            output_key=args.output_key,
            mask_prompt=args.mask_prompt,
            sample_limit=args.limit_eval,
        )
        print(f"Eval samples: {len(eval_dataset)}")
    else:
        eval_dataset = None
        print("Validation split disabled.")

    return train_dataset, eval_dataset


def prepare_model(args):
    print(f"Loading base model from '{args.model}'...")
    model, tokenizer = load_model(args.model, tokenizer_config={"trust_remote_code": True})
    model.freeze()

    if args.num_layers != -1 and args.num_layers <= 0:
        raise ValueError("--num-layers must be > 0 or -1 to indicate all layers.")

    if args.num_layers != -1 and not hasattr(model, "layers"):
        raise AttributeError(
            "The loaded model does not expose a 'layers' attribute required for selective fine-tuning."
        )

    lora_config = {
        "rank": args.lora_rank,
        "dropout": args.lora_dropout,
        "scale": args.lora_alpha,
    }

    if args.finetune_mode == "lora":
        print("Injecting LoRA adapters...")
        linear_to_lora_layers(
            model,
            num_layers=args.num_layers,
            config=lora_config,
            use_dora=False,
        )
    else:
        if args.num_layers == -1:
            print("Enabling full-parameter training (all layers).")
            model.unfreeze()
        else:
            print(f"Enabling full-parameter training on top {args.num_layers} layers.")
            for layer in model.layers[-args.num_layers :]:
                layer.unfreeze()
            if hasattr(model, "head"):
                model.head.unfreeze()
            if hasattr(model, "lm_head"):
                model.lm_head.unfreeze()

    print_trainable_parameters(model)

    if args.resume_adapter:
        adapter_path = Path(args.resume_adapter)
        load_path = adapter_path
        if adapter_path.is_dir():
            load_path = adapter_path / "adapters.safetensors"
        if not load_path.exists():
            raise FileNotFoundError(f"Resume adapter path not found: {load_path}")
        print(f"Loading adapter weights from '{load_path}'...")
        model.load_weights(str(load_path), strict=False)

    return model, tokenizer


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args()

    mx.random.seed(args.seed)
    np.random.seed(args.seed)

    model, tokenizer = prepare_model(args)
    train_dataset, eval_dataset = prepare_datasets(args, tokenizer)

    if len(train_dataset) < args.batch_size:
        raise ValueError(
            "Training dataset smaller than the batch size. "
            "Lower --batch-size or provide more samples."
        )

    adapter_dir = Path(args.output_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    config_snapshot = {
        "model": args.model,
        "dataset_name": args.dataset_name,
        "train_split": args.train_split,
        "eval_split": args.eval_split,
        "batch_size": args.batch_size,
        "iters": args.iters,
        "learning_rate": args.learning_rate,
        "max_seq_length": args.max_seq_length,
        "steps_per_report": args.steps_per_report,
        "steps_per_eval": args.steps_per_eval,
        "steps_per_save": args.steps_per_save,
        "num_layers": args.num_layers,
        "finetune_mode": args.finetune_mode,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "mask_prompt": args.mask_prompt,
        "system_prompt": args.system_prompt,
        "instruction_key": args.instruction_key,
        "input_key": args.input_key,
        "output_key": args.output_key,
        "limit_train": args.limit_train,
        "limit_eval": args.limit_eval,
        "grad_checkpoint": args.grad_checkpoint,
        "seed": args.seed,
    }
    save_config(config_snapshot, adapter_dir / "run_config.json")

    training_args = TrainingArgs(
        batch_size=args.batch_size,
        iters=args.iters,
        val_batches=-1,
        steps_per_report=args.steps_per_report,
        steps_per_eval=args.steps_per_eval,
        steps_per_save=args.steps_per_save,
        max_seq_length=args.max_seq_length,
        grad_checkpoint=args.grad_checkpoint,
        adapter_file=adapter_dir / "adapters.safetensors",
    )

    optimizer = optim.Adam(learning_rate=args.learning_rate)

    print("Starting fine-tuning...")
    train(
        model=model,
        optimizer=optimizer,
        train_dataset=CacheDataset(train_dataset),
        val_dataset=CacheDataset(eval_dataset) if eval_dataset else CacheDataset(train_dataset),
        args=training_args,
    )

    if not args.skip_final_eval and eval_dataset:
        print("Running final validation...")
        val_loss = evaluate(
            model=model,
            dataset=CacheDataset(eval_dataset),
            batch_size=args.batch_size,
            num_batches=-1,
            max_seq_length=args.max_seq_length,
        )
        val_ppl = float(np.exp(val_loss))
        metrics = {"val_loss": float(val_loss), "val_perplexity": val_ppl}
        print(f"Final validation loss: {val_loss:.4f} | perplexity: {val_ppl:.2f}")
        with open(adapter_dir / "final_metrics.json", "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, ensure_ascii=False, indent=2)
    elif args.skip_final_eval:
        print("Skipping final validation as requested.")

    print(f"Adapter weights stored in: {adapter_dir}")


if __name__ == "__main__":
    main()
