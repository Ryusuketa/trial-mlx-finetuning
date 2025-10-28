## trial finetuning with mlx 

download and convert models with mlx\_lm
```
mlx_lm.convert --hf-path openai/gpt-oss-20b --mlx-path models/gpt-oss-20b-mlx
```
The saved path is showed in terminal like "/Users/$USER/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"
copy the safetensors from this dir to current dir.

## Example commands

- Show the new fine-tuning CLI options:
  ```
  uv run python main.py --help
  ```

- Quick smoke test (small sample, short run):
  ```
  uv run python main.py \
    --model ./models/gpt-oss-20b-mlx \
    --train-split "train[:2%]" \
    --eval-split "train[98%:]" \
    --limit-train 128 \
    --limit-eval 64 \
    --iters 30 \
    --batch-size 2 \
    --output-dir runs/smoke \
    --finetune-mode lora
  ```

- Resume a longer LoRA run and keep validation enabled:
  ```
  uv run python main.py \
    --model ./models/gpt-oss-20b-mlx \
    --batch-size 4 \
    --iters 500 \
    --learning-rate 5e-5 \
    --num-layers 16 \
    --finetune-mode lora \
    --resume-adapter runs/smoke \
    --output-dir runs/full
  ```

- Full-parameter fine-tune on the top 24 transformer blocks:
  ```
  uv run python main.py \
    --model ./models/gpt-oss-20b-mlx \
    --batch-size 2 \
    --iters 200 \
    --learning-rate 2e-5 \
    --num-layers 24 \
    --finetune-mode full \
    --output-dir runs/full-top24
  ```

- Generate trial prompts after fine-tuning (uses adapters from `runs/full`):
  ```
  uv run python -m mlx_lm.generate \
    --model ./models/gpt-oss-20b-mlx \
    --adapter-path runs/full \
    --prompt "以下の指示に従って回答してください: 日本の茶道の基本的な流れをわかりやすく説明してください。"
  ```
