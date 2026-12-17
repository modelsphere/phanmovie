#!/usr/bin/env bash
# Compare identical seeds on two GPUs with and without a style LoRA.
set -eu

ROOT="${PHANMOVIE_MODEL_ROOT:-/mnt/models/LTX-2.5}"
OUT="${OUTPUT_DIR:-outputs/lora-comparison}"
PROMPT="${PROMPT:-a cat walking through a garden}"
SEED="${SEED:-10}"
LORA="${PHANMOVIE_STYLE_LORA_PATH:?set the path to a style LoRA}"

mkdir -p "$OUT"
export PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"

common=(--transformer-path "$ROOT/diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors"
        --text-encoder-path "$ROOT/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
        --video-vae-path "$ROOT/vae/ltx-2.5-video-vae-bf16.safetensors"
        --audio-vae-path "$ROOT/vae/ltx-2.5-audio-vae-bf16.safetensors"
        --duration-head-path "$ROOT/model_patches/ltx-2.5-duration-head-bf16.safetensors"
        --distilled-lora "$ROOT/loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors" 0.8
        --spatial-upsampler-path "$ROOT/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
        --height 1024 --width 1536 --num-frames 97 --frame-rate 24
        --seed "$SEED" --prompt "$PROMPT")

echo "prompt: $PROMPT"
echo "seed  : $SEED"

CUDA_VISIBLE_DEVICES="${GPU_A:-0}" python3 -m phanmovie_executor.pipelines.ti2vid \
    "${common[@]}" --output-path "$OUT/no_style_lora.mp4" \
    > "$OUT/no_style_lora.log" 2>&1 &
PID_A=$!

CUDA_VISIBLE_DEVICES="${GPU_B:-1}" python3 -m phanmovie_executor.pipelines.ti2vid \
    "${common[@]}" --lora "$LORA" 1.0 --output-path "$OUT/with_style_lora.mp4" \
    > "$OUT/with_style_lora.log" 2>&1 &
PID_B=$!

wait $PID_A; echo "no_style_lora   rc=$?"
wait $PID_B; echo "with_style_lora rc=$?"

ls -l "$OUT"/*.mp4 2>/dev/null
