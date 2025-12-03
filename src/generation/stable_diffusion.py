from PIL import Image
import random
import os


class StableDiffusionGenerator:
    """Wrapper for Stable Diffusion image generation."""
    
    def __init__(self, model_id="stable-diffusion-v1-5/stable-diffusion-v1-5"):
        """
        Initialize the Stable Diffusion generator.
        
        Args:
            model_id: HuggingFace model ID or path to local model
        """
        self.model_id = model_id
        self.pipe = None
        self.device = None
        self.torch = None
        self.load_model()
        
    def load_model(self):
        """Load the Stable Diffusion model."""
        try:
            import torch
            self.torch = torch
            
            # Check for GPU
            if torch.cuda.is_available():
                self.device = "cuda"
                print(f"CUDA available: {torch.cuda.get_device_name(0)}")
            else:
                self.device = "cpu"
                print("CUDA not available, using CPU (this will be slow)")
            
            print(f"Loading Stable Diffusion model: {self.model_id}")
            print("This may take a few minutes on first run...")
            
            from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
            
            # Determine dtype based on device
            if self.device == "cuda":
                dtype = torch.float16
            else:
                dtype = torch.float32
            
            # Load the pipeline
            self.pipe = StableDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False,
                use_safetensors=True
            )
            
            # Use DPM++ scheduler for faster, higher quality results
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipe.scheduler.config
            )
            
            # Move to device
            self.pipe = self.pipe.to(self.device)
            
            # Enable memory optimizations
            if self.device == "cuda":
                try:
                    # Try to enable memory efficient attention
                    self.pipe.enable_attention_slicing(1)
                    print("Enabled attention slicing for memory efficiency")
                except Exception as e:
                    print(f"Could not enable attention slicing: {e}")
                    
                try:
                    # Enable VAE slicing for large images
                    self.pipe.enable_vae_slicing()
                    print("Enabled VAE slicing")
                except Exception:
                    pass
                    
            print("Model loaded successfully!")
            print(f"Ready to generate on {self.device.upper()}")
            
        except ImportError as e:
            print(f"Import error: {e}")
            print("Please install: pip install diffusers transformers accelerate")
            self.pipe = None
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Running in demo mode without Stable Diffusion.")
            self.pipe = None
        
    def generate_image(self, prompt, negative_prompt=None, num_inference_steps=20,
                       guidance_scale=7.5, width=512, height=512, seed=-1,
                       callback=None):
        """
        Generate an image from a text prompt.
        
        Args:
            prompt: Text description of the desired image
            negative_prompt: What to avoid in the image
            num_inference_steps: Number of denoising steps (higher = better quality)
            guidance_scale: How closely to follow the prompt
            width: Output image width
            height: Output image height
            seed: Random seed (-1 for random)
            callback: Progress callback function(step, total)
            
        Returns:
            PIL Image
        """
        if self.pipe is None:
            raise RuntimeError("Model not loaded - cannot generate")
            
        # Set seed for reproducibility
        if seed == -1:
            seed = random.randint(0, 2147483647)
        
        generator = self.torch.Generator(device=self.device).manual_seed(seed)
        print(f"Using seed: {seed}")
        
        # Default negative prompt optimized for Minecraft textures
        if negative_prompt is None:
            negative_prompt = (
                "blurry, low quality, distorted, deformed, ugly, "
                "realistic, photograph, photo, 3d render, "
                "watermark, signature, text, logo, "
                "out of frame, cropped, bad anatomy"
            )
        
        # Enhance prompt for better Minecraft-style texture results
        enhanced_prompt = (
            f"{prompt}, "
            "minecraft style texture, flat 2D image, "
            "game texture asset, "
            "vibrant colors."
        )
        
        print(f"Generating with prompt: {enhanced_prompt[:100]}...")
        
        # Create step callback wrapper
        step_count = [0]
        def step_callback(pipe, step, timestep, callback_kwargs):
            step_count[0] = step + 1
            if callback:
                callback(step + 1, num_inference_steps)
            return callback_kwargs
        
        # Generate the image
        try:
            with self.torch.inference_mode():
                result = self.pipe(
                    prompt=enhanced_prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    width=width,
                    height=height,
                    generator=generator,
                    callback_on_step_end=step_callback
                )
            
            image = result.images[0]
            print(f"Generation complete! Seed: {seed}")
            return image
            
        except Exception as e:
            print(f"Generation error: {e}")
            raise
    
    def generate_texture(self, prompt, size=512, steps=25, seed=-1, callback=None):
        """
        Generate a texture optimized for Minecraft.
        
        Args:
            prompt: Description of the texture (e.g., "stone", "wood planks")
            size: Output size (will be square)
            steps: Number of inference steps
            seed: Random seed
            callback: Progress callback
            
        Returns:
            PIL Image
        """
        # Add minecraft-specific prompt enhancements
        texture_prompt = f"{prompt} texture, minecraft block texture"
        
        return self.generate_image(
            prompt=texture_prompt,
            num_inference_steps=steps,
            guidance_scale=8.0,  # Slightly higher for textures
            width=size,
            height=size,
            seed=seed,
            callback=callback
        )
    
    def process_prompt(self, prompt):
        """Preprocess the prompt for better results."""
        return prompt.strip()
    
    def save_image(self, image, output_path):
        """Save the generated image."""
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        image.save(output_path)
        print(f"Saved image to: {output_path}")
        
    def generate_and_save(self, prompt, output_path, **kwargs):
        """Generate an image and save it to a file."""
        processed_prompt = self.process_prompt(prompt)
        image = self.generate_image(processed_prompt, **kwargs)
        self.save_image(image, output_path)
        return image


class StableDiffusion:
    """Legacy class for backward compatibility."""
    
    def __init__(self, model_path=None):
        self.model_path = model_path
        self._generator = None
        
    @property
    def generator(self):
        if self._generator is None:
            model_id = self.model_path if self.model_path else "stable-diffusion-v1-5/stable-diffusion-v1-5"
            self._generator = StableDiffusionGenerator(model_id)
        return self._generator

    def load_model(self):
        _ = self.generator

    def generate_image(self, prompt, **kwargs):
        return self.generator.generate_image(prompt, **kwargs)

    def process_prompt(self, prompt):
        return self.generator.process_prompt(prompt)

    def save_image(self, image, output_path):
        self.generator.save_image(image, output_path)

    def generate_and_save(self, prompt, output_path, **kwargs):
        return self.generator.generate_and_save(prompt, output_path, **kwargs)