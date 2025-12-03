import argparse
import json
import math
import os
import shutil
import time
import warnings
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import CLIPTokenizer

from diffusers import DDPMScheduler, StableDiffusionPipeline, DPMSolverMultistepScheduler

warnings.filterwarnings("ignore")

DEFAULT_NEGATIVE_PROMPTS = []


def detect_device() -> Tuple[torch.device, str]:
    """Detect best available device: CUDA (including ROCm) or CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        
        # Check if ROCm or CUDA
        hip_version = getattr(torch.version, "hip", None)
        if hip_version:
            backend = f"ROCm ({hip_version})"
        else:
            cuda_version = torch.version.cuda or "unknown"
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            backend = f"CUDA {cuda_version}"
            print(f"   GPU: {gpu_name}")
            print(f"   VRAM: {vram_gb:.1f} GB")
        
        print(f"Using {backend}")
        return device, backend
    
    print("CUDA not available, falling back to CPU (training will be very slow).")
    return torch.device("cpu"), "CPU"


class StylePaletteDataset(Dataset):
    """Loads training images and enriches prompts with style and palette hints."""

    def __init__(self, data_dir: Union[str, Path], tokenizer: CLIPTokenizer, size: int = 512):
        self.data_dir = Path(data_dir)
        captions_path = self.data_dir / "captions.json"
        if not captions_path.exists():
            raise FileNotFoundError(f"Expected captions.json inside {self.data_dir}")

        with open(captions_path, "r", encoding="utf-8") as fp:
            raw = json.load(fp)

        images_dir = self.data_dir / "images"
        self.entries = []
        for filename, payload in raw.items():
            img_path = images_dir / filename
            if not img_path.exists():
                continue

            if isinstance(payload, str):
                caption_text = payload
                style = []
                palette = []
            else:
                caption_text = payload.get("caption", "")
                style = payload.get("style", [])
                palette = payload.get("palette", [])
                if isinstance(style, str):
                    style = [style]
                if isinstance(palette, str):
                    palette = [palette]

            prompt = self._build_prompt(caption_text, style, palette)
            tokens = tokenizer(
                prompt,
                truncation=True,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                return_tensors="pt"
            )

            self.entries.append({
                "file": filename,
                "prompt": prompt,
                "input_ids": tokens.input_ids[0]
            })

        if not self.entries:
            raise ValueError("No valid entries found in captions.json")

        self.size = size
        self.tokenizer = tokenizer
        self.images_dir = images_dir
        print(f"Loaded {len(self.entries)} style/palette annotated prompts.")

    @staticmethod
    def _build_prompt(base: str, style: List[str], palette: List[str]) -> str:
        parts: List[str] = []
        if base:
            parts.append(base.strip())
        if style:
            parts.append("Style cues: " + ", ".join(style))
        if palette:
            parts.append("Color palette notes: " + ", ".join(palette))
        parts.append("Maintain crisp lighting and painterly textures.")
        return " | ".join(parts)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict:
        entry = self.entries[idx]
        image_path = self.images_dir / entry["file"]
        image = Image.open(image_path).convert("RGB")
        image = image.resize((self.size, self.size), Image.LANCZOS)
        array = np.array(image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        tensor = (tensor - 0.5) * 2.0

        return {
            "pixel_values": tensor,
            "input_ids": entry["input_ids"],
            "prompt": entry["prompt"],
        }


class EMAModel:
    """Simple EMA wrapper for UNet weights."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow: dict = {
            name: param.detach().clone() 
            for name, param in model.named_parameters() 
            if param.requires_grad
        }
        self._backup: Optional[dict] = None

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self.shadow[name].mul_(self.decay).add_(param, alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module):
        self._backup = {
            name: param.detach().clone() 
            for name, param in model.named_parameters() 
            if param.requires_grad
        }
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self, model: torch.nn.Module):
        if self._backup is None:
            return
        for name, param in model.named_parameters():
            if name in self._backup:
                param.copy_(self._backup[name])
        self._backup = None


def save_checkpoint(
    pipeline: StableDiffusionPipeline, 
    output_dir: Path, 
    use_ema: bool, 
    ema: Optional[EMAModel]
):
    """Save pipeline checkpoint, optionally using EMA weights."""
    os.makedirs(output_dir, exist_ok=True)
    if use_ema and ema is not None:
        ema.apply_to(pipeline.unet)
    pipeline.save_pretrained(output_dir, safe_serialization=True)
    if use_ema and ema is not None:
        ema.restore(pipeline.unet)
    print(f"   Saved checkpoint to {output_dir}")


@torch.no_grad()
def generate_sample(
    pipeline: StableDiffusionPipeline,
    prompt: str,
    output_path: str,
    device: torch.device,
    ema: Optional[EMAModel] = None,
    use_ema: bool = True,
    negative_prompt: Optional[str] = None,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    seed: int = 42,
):
    """Generate a sample image for progress tracking."""
    was_training = pipeline.unet.training
    pipeline.unet.eval()

    # Swap to DPMSolver++ for faster sampling
    orig_scheduler = pipeline.scheduler
    try:
        pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
            orig_scheduler.config, use_karras_sigmas=True
        )
    except Exception:
        pass

    # Apply EMA weights if available
    if use_ema and ema is not None:
        ema.apply_to(pipeline.unet)

    # Generate
    image = pipeline(
        prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        negative_prompt=negative_prompt,
        generator=torch.Generator(device=device).manual_seed(seed),
    ).images[0]

    # Restore
    if use_ema and ema is not None:
        ema.restore(pipeline.unet)
    pipeline.scheduler = orig_scheduler

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    image.save(output_path)
    print(f"   Saved sample to {output_path}")

    if was_training:
        pipeline.unet.train()

    return image


def train(args: argparse.Namespace):
    """Main training loop."""
    device, backend = detect_device()
    
    # Force FP32 for training stability (FP16 often causes NaN)
    dtype = torch.float32
    print("Using FP32 precision for training stability")

    # Load pipeline
    print(f"\nLoading model: {args.model_id}")
    load_kwargs = {
        "torch_dtype": dtype,
        "safety_checker": None,
        "requires_safety_checker": False,
    }
    if args.force_download:
        load_kwargs["force_download"] = True
        print("   Forcing fresh download...")

    pipeline = StableDiffusionPipeline.from_pretrained(args.model_id, **load_kwargs)
    tokenizer = pipeline.tokenizer

    # Move to device
    pipeline = pipeline.to(device)
    pipeline.vae.to(device, dtype=dtype)
    pipeline.text_encoder.to(device, dtype=dtype)
    pipeline.unet.to(device, dtype=dtype)

    # Set modes
    pipeline.vae.eval()
    pipeline.text_encoder.eval()
    pipeline.unet.train()

    # Enable memory optimizations
    print("\nEnabling memory optimizations...")
    pipeline.unet.enable_gradient_checkpointing()
    print("   Gradient checkpointing enabled")

    if hasattr(pipeline.unet, "enable_attention_slicing"):
        try:
            pipeline.unet.enable_attention_slicing(1)
            print("   Attention slicing enabled")
        except Exception as e:
            print(f"   Attention slicing not available: {e}")

    # Load scheduler for training
    scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

    # Prepare dataset
    dataset = StylePaletteDataset(args.data_dir, tokenizer, size=args.image_size)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # Setup optimizer
    optimizer = torch.optim.AdamW(
        pipeline.unet.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    )

    # EMA
    ema = EMAModel(pipeline.unet, decay=args.ema_decay) if args.use_ema else None

    # AMP scaler (only for FP32 weights with autocast)
    use_amp = device.type == "cuda" and not args.force_fp32 and dtype == torch.float32
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Create output directories
    output_dir = Path(args.output_dir)
    progress_dir = output_dir / "training_progress"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(progress_dir, exist_ok=True)

    # Build negative prompt string
    negative_prompt_str = ", ".join(args.negative_prompts) if args.negative_prompts else None

    # Print training config
    print(f"\nStarting training on {backend}")
    print(f"   Epochs: {args.epochs}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Gradient accumulation: {args.gradient_accumulation}")
    print(f"   Learning rate: {args.learning_rate}")
    print(f"   Steps per epoch: {len(dataloader)}")
    print(f"   AMP enabled: {use_amp}")
    if args.use_ema:
        print(f"   EMA enabled (decay={args.ema_decay})")
    if args.noise_offset > 0:
        print(f"   Noise offset: {args.noise_offset}")

    # Generate pre-training sample
    if args.test_prompt:
        print("\nGenerating pre-training sample...")
        generate_sample(
            pipeline, args.test_prompt,
            str(progress_dir / "epoch_000.png"),
            device, ema, use_ema=args.use_ema,
            negative_prompt=negative_prompt_str,
            guidance_scale=args.guidance_scale,
        )

    # Training loop
    global_step = 0

    for epoch in range(args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"{'='*60}")

        start_time = time.time()
        epoch_loss = 0.0
        pipeline.unet.train()

        progress = tqdm(dataloader, desc=f"Epoch {epoch + 1}", ncols=100)

        for step, batch in enumerate(progress):
            pixel_values = batch["pixel_values"].to(device, dtype=dtype)
            input_ids = batch["input_ids"].to(device)

            # Encode images to latent space
            with torch.no_grad():
                latents = pipeline.vae.encode(pixel_values).latent_dist.sample()
                latents = latents * pipeline.vae.config.scaling_factor
                
                # Check for NaN in latents
                if torch.isnan(latents).any():
                    print(f"   Warning: NaN detected in latents, skipping batch")
                    continue

            # Add noise
            noise = torch.randn_like(latents)
            if args.noise_offset > 0:
                noise = noise + args.noise_offset * torch.randn(
                    (noise.shape[0], noise.shape[1], 1, 1),
                    device=device,
                    dtype=dtype,
                )

            timesteps = torch.randint(
                0,
                scheduler.config.num_train_timesteps,
                (latents.shape[0],),
                device=device,
                dtype=torch.long,
            )
            noisy_latents = scheduler.add_noise(latents, noise, timesteps)

            # Always clamp to prevent overflow
            noisy_latents = torch.clamp(noisy_latents, -5.0, 5.0)

            # Get text embeddings
            with torch.no_grad():
                encoder_hidden_states = pipeline.text_encoder(input_ids)[0]

            # Forward pass
            model_pred = pipeline.unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states,
                return_dict=False,
            )[0]
            
            # Check for NaN in prediction
            if torch.isnan(model_pred).any():
                print(f"   Warning: NaN in model prediction, skipping batch")
                optimizer.zero_grad()
                continue
                
            raw_loss = torch.nn.functional.mse_loss(model_pred, noise)
            
            # Skip if loss is NaN
            if torch.isnan(raw_loss):
                print(f"   Warning: NaN loss detected, skipping batch")
                optimizer.zero_grad()
                continue

            loss = raw_loss / args.gradient_accumulation

            # Backward pass
            loss.backward()

            # Optimizer step
            should_step = (
                (step + 1) % args.gradient_accumulation == 0
            ) or (step == len(dataloader) - 1)

            if should_step:
                torch.nn.utils.clip_grad_norm_(pipeline.unet.parameters(), args.clip_norm)
                optimizer.step()

                optimizer.zero_grad()

                if ema is not None:
                    ema.update(pipeline.unet)

                global_step += 1
                epoch_loss += raw_loss.item()
                progress.set_postfix(loss=raw_loss.item(), step=global_step)

                if args.max_steps and global_step >= args.max_steps:
                    break

        # Epoch summary
        duration = time.time() - start_time
        avg_loss = epoch_loss / max(1, len(dataloader))
        print(f"\n   Epoch completed in {duration:.1f}s, avg_loss={avg_loss:.4f}")

        # Generate progress sample
        if args.test_prompt:
            generate_sample(
                pipeline, args.test_prompt,
                str(progress_dir / f"epoch_{epoch + 1:03d}.png"),
                device, ema, use_ema=args.use_ema,
                negative_prompt=negative_prompt_str,
                guidance_scale=args.guidance_scale,
            )

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0:
            checkpoint_dir = output_dir / "checkpoints"
            if checkpoint_dir.exists():
                shutil.rmtree(checkpoint_dir)
            save_checkpoint(pipeline, checkpoint_dir, args.use_ema, ema)

            # Archive every 5 epochs
            if (epoch + 1) % 5 == 0:
                archive_dir = output_dir / "checkpoints_archive" / f"checkpoint-{epoch + 1}"
                save_checkpoint(pipeline, archive_dir, args.use_ema, ema)

        if args.max_steps and global_step >= args.max_steps:
            break

    # Save final model
    final_dir = output_dir / "final"
    save_checkpoint(pipeline, final_dir, args.use_ema, ema)
    print(f"\nTraining complete on {backend}! Final model saved to {final_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Stable Diffusion with style/palette prompts (CUDA/ROCm)"
    )
    
    # Paths
    parser.add_argument("--data-dir", default="training_data", help="Training data directory")
    parser.add_argument("--output-dir", default="training_progress", help="Output directory")
    parser.add_argument("--model-id", default="runwayml/stable-diffusion-v1-5", help="Base model")
    parser.add_argument("--force-download", action="store_true", help="Force re-download model")
    
    # Training params
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--gradient-accumulation", type=int, default=6, help="Gradient accumulation steps")
    parser.add_argument("--max-steps", type=int, default=0, help="Max optimizer steps (0=unlimited)")
    parser.add_argument("--clip-norm", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--image-size", type=int, default=512, help="Training image size")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    
    # Model options
    parser.add_argument("--force-fp32", action="store_true", help="Force FP32 precision")
    parser.add_argument("--use-ema", action="store_true", default=True, help="Use EMA weights")
    parser.add_argument("--ema-decay", type=float, default=0.999, help="EMA decay rate")
    parser.add_argument("--noise-offset", type=float, default=0.0, help="Noise offset for training")
    parser.add_argument("--clamp-latents", action="store_true", help="Clamp noisy latents")
    
    # Checkpointing
    parser.add_argument("--save-every", type=int, default=1, help="Save checkpoint every N epochs")
    
    # Generation
    parser.add_argument(
        "--test-prompt", 
        default="red-pink bricks, offset each row, with distinct white mortar lines.",
        help="Prompt for progress images"
    )
    parser.add_argument("--guidance-scale", type=float, default=7.5, help="CFG scale for samples")
    parser.add_argument(
        "--negative-prompts", 
        nargs="*", 
        default=DEFAULT_NEGATIVE_PROMPTS,
        help="Negative prompts for generation"
    )

    args = parser.parse_args()
    
    if args.gradient_accumulation < 1:
        parser.error("--gradient-accumulation must be at least 1")
    
    return args


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    train(args)