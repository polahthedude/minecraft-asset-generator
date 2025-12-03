from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                             QWidget, QSplitter, QFrame, QSizePolicy)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from gui.console_output import ConsoleOutput
from gui.prompt_input import PromptInput
from gui.image_preview import ImagePreview
from gui.texture_tiled_view import TextureTiledView
from gui.cube_3d_viewer import Cube3DViewer
from gui.texture_adjustments import TextureAdjustments
from PIL import Image

# Lazy import for stable diffusion
StableDiffusionGenerator = None

def get_generator_class():
    global StableDiffusionGenerator
    if StableDiffusionGenerator is None:
        try:
            from generation.stable_diffusion import StableDiffusionGenerator as SDGen
            StableDiffusionGenerator = SDGen
        except ImportError:
            StableDiffusionGenerator = None
    return StableDiffusionGenerator


class ModelLoadThread(QThread):
    """Background thread for loading the Stable Diffusion model."""
    progress = pyqtSignal(str)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    
    def __init__(self, model_id="stable-diffusion-v1-5/stable-diffusion-v1-5"):
        super().__init__()
        self.model_id = model_id
        
    def run(self):
        try:
            self.progress.emit("Importing torch...")
            import torch
            
            # Check for GPU
            if torch.cuda.is_available():
                device = "cuda"
                self.progress.emit(f"CUDA available: {torch.cuda.get_device_name(0)}")
            else:
                device = "cpu"
                self.progress.emit("CUDA not available, using CPU (this will be slow)")
            
            self.progress.emit(f"Loading Stable Diffusion model: {self.model_id}")
            self.progress.emit("This may take a few minutes on first run...")
            
            from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
            
            # Determine dtype based on device
            if device == "cuda":
                dtype = torch.float16
            else:
                dtype = torch.float32
            
            self.progress.emit("Downloading/loading pipeline components...")
            
            # Load the pipeline
            pipe = StableDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False,
                use_safetensors=True
            )
            
            self.progress.emit("Configuring scheduler...")
            
            # Use DPM++ scheduler for faster, higher quality results
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config
            )
            
            self.progress.emit(f"Moving model to {device.upper()}...")
            
            # Move to device
            pipe = pipe.to(device)
            
            # Enable memory optimizations
            if device == "cuda":
                try:
                    pipe.enable_attention_slicing(1)
                    self.progress.emit("Enabled attention slicing for memory efficiency")
                except Exception:
                    pass
                    
                try:
                    pipe.enable_vae_slicing()
                    self.progress.emit("Enabled VAE slicing")
                except Exception:
                    pass
            
            self.progress.emit("Model loaded successfully!")
            self.progress.emit(f"Ready to generate on {device.upper()}")
            
            # Create a simple wrapper object to return
            class GeneratorWrapper:
                def __init__(self, pipeline, torch_module, dev):
                    self.pipe = pipeline
                    self.torch = torch_module
                    self.device = dev
                    
            wrapper = GeneratorWrapper(pipe, torch, device)
            self.finished.emit(wrapper)
            
        except ImportError as e:
            self.error.emit(f"Import error: {e}\nPlease install: pip install diffusers transformers accelerate")
        except Exception as e:
            self.error.emit(f"Error loading model: {e}")


class GenerationThread(QThread):
    """Background thread for image generation."""
    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    
    def __init__(self, generator, prompt, settings):
        super().__init__()
        self.generator = generator
        self.prompt = prompt
        self.settings = settings
        
    def run(self):
        try:
            def progress_callback(step, total):
                self.progress.emit(step, total, "")
            
            # Get settings
            num_inference_steps = self.settings.get('num_inference_steps', 20)
            guidance_scale = self.settings.get('guidance_scale', 7.5)
            width = self.settings.get('image_size', 512)
            height = self.settings.get('image_size', 512)
            seed = self.settings.get('seed', -1)
            enhance_prompt = self.settings.get('enhance_prompt', True)
            
            import random
            if seed == -1:
                seed = random.randint(0, 2147483647)
                
            generator = self.generator.torch.Generator(device=self.generator.device).manual_seed(seed)
            
            # Default negative prompt for Minecraft textures
            negative_prompt = (
                "blurry, low quality, distorted, deformed, ugly, "
                "realistic, photograph, photo, 3d render, "
                "watermark, signature, text, logo, "
                "out of frame, cropped, bad anatomy"
            )
            
            # Use enhanced or raw prompt based on setting
            if enhance_prompt:
                final_prompt = (
                    f"{self.prompt}, "
                    "minecraft style texture, pixel art, 16-bit graphics, "
                    "seamless tileable pattern, game texture asset, "
                    "clean edges, vibrant colors, high contrast"
                )
            else:
                final_prompt = self.prompt
            
            # Create step callback wrapper
            def step_callback(pipe, step, timestep, callback_kwargs):
                self.progress.emit(step + 1, num_inference_steps, "")
                return callback_kwargs
            
            # Generate the image
            with self.generator.torch.inference_mode():
                result = self.generator.pipe(
                    prompt=final_prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    width=width,
                    height=height,
                    generator=generator,
                    callback_on_step_end=step_callback
                )
            
            self.finished.emit(result.images[0])
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    """Main application window matching the wireframe layout."""
    
    def __init__(self):
        super().__init__()
        self.generator = None
        self.generation_thread = None
        self.current_image = None
        
        self.setWindowTitle("Minecraft Asset Generator - AI Texture Tool")
        self.setGeometry(100, 100, 1200, 800)
        self.setMinimumSize(900, 600)
        
        self.init_ui()
        self.init_generator()
        
    def init_ui(self):
        """Initialize the user interface."""
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)
        
        # Top section: main content area
        content_splitter = QSplitter(Qt.Horizontal)
        content_splitter.setHandleWidth(5)
        
        # Left panel: Image preview with selection
        left_panel = QFrame()
        left_panel.setFrameStyle(QFrame.StyledPanel)
        left_panel.setStyleSheet("QFrame { background-color: #f5f5f5; border: 1px solid #ccc; }")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(5, 5, 5, 5)
        
        self.image_preview = ImagePreview()
        self.image_preview.selection_changed.connect(self.on_selection_changed)
        left_layout.addWidget(self.image_preview)
        
        content_splitter.addWidget(left_panel)
        
        # Middle panel: Tiled view and 3D cube
        middle_panel = QWidget()
        middle_layout = QVBoxLayout(middle_panel)
        middle_layout.setContentsMargins(0, 0, 0, 0)
        middle_layout.setSpacing(10)
        
        # Tiled texture view
        texture_frame = QFrame()
        texture_frame.setFrameStyle(QFrame.StyledPanel)
        texture_frame.setStyleSheet("background-color: #f5f5f5; border: 1px solid #ccc;")
        texture_frame_layout = QVBoxLayout(texture_frame)
        texture_frame_layout.setContentsMargins(0, 0, 0, 0)
        self.texture_view = TextureTiledView()
        texture_frame_layout.addWidget(self.texture_view)
        middle_layout.addWidget(texture_frame, 1)
        
        # 3D Cube viewer
        self.cube_viewer = Cube3DViewer()
        cube_frame = QFrame()
        cube_frame.setFrameStyle(QFrame.StyledPanel)
        cube_frame.setStyleSheet("background-color: #f5f5f5; border: 1px solid #ccc;")
        cube_layout = QVBoxLayout(cube_frame)
        cube_layout.setContentsMargins(0, 0, 0, 0)
        cube_layout.addWidget(self.cube_viewer)
        middle_layout.addWidget(cube_frame, 1)
        
        content_splitter.addWidget(middle_panel)
        
        # Right panel: Texture adjustments
        right_panel = QFrame()
        right_panel.setFrameStyle(QFrame.StyledPanel)
        right_panel.setStyleSheet("QFrame { background-color: #f5f5f5; border: 1px solid #ccc; }")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(5, 5, 5, 5)
        
        self.texture_adjustments = TextureAdjustments()
        self.texture_adjustments.adjustments_changed.connect(self.on_adjustments_changed)
        right_layout.addWidget(self.texture_adjustments)
        
        content_splitter.addWidget(right_panel)
        content_splitter.setSizes([500, 350, 250])
        
        main_layout.addWidget(content_splitter, 1)
        
        # Bottom section: Prompt input and fine-tune controls
        bottom_panel = QFrame()
        bottom_panel.setFrameStyle(QFrame.StyledPanel)
        bottom_panel.setStyleSheet("QFrame { background-color: #e8e8e8; border: 1px solid #ccc; }")
        bottom_layout = QVBoxLayout(bottom_panel)
        bottom_layout.setContentsMargins(10, 10, 10, 10)
        
        self.prompt_input = PromptInput()
        self.prompt_input.generate_signal.connect(self.on_generate)
        self.prompt_input.selection_transform_changed.connect(self.on_transform_slider_changed)
        self.prompt_input.perspective_changed.connect(self.on_perspective_changed)
        bottom_layout.addWidget(self.prompt_input)
        
        main_layout.addWidget(bottom_panel)
        
        # Console window (separate window)
        self.console_output = ConsoleOutput()
        self.console_output.setGeometry(1320, 100, 500, 400)
        
        # Thread references
        self.model_load_thread = None
        
    def on_transform_slider_changed(self, x, y, size):
        """Handle transform slider changes - update selection box."""
        from PyQt5.QtCore import QRect
        self.image_preview.selection_overlay.set_selection(QRect(x, y, size, size), emit_signal=False)
        # Manually trigger texture update
        selection = self.image_preview.get_selected_region()
        if selection:
            self.texture_adjustments.set_image(selection)
    
    def on_perspective_changed(self, h_persp, v_persp, h_skew, v_skew, rotation):
        """Handle perspective slider changes - update generated image."""
        self.image_preview.set_perspective(h_persp, v_persp, h_skew, v_skew, rotation)
        
    def init_generator(self):
        """Initialize the Stable Diffusion generator in a background thread."""
        self.console_output.show()
        self.console_output.log_info("Initializing Stable Diffusion...")
        self.console_output.log_info("Loading model in background - UI will remain responsive")
        self.console_output.log_info("This may take a few minutes on first run...")
        
        # Disable generate button while loading
        self.prompt_input.set_enabled(False)
        self.prompt_input.generate_button.setText("Loading Model...")
        
        # Start model loading in background thread
        self.model_load_thread = ModelLoadThread()
        self.model_load_thread.progress.connect(self.on_model_load_progress)
        self.model_load_thread.finished.connect(self.on_model_load_complete)
        self.model_load_thread.error.connect(self.on_model_load_error)
        self.model_load_thread.start()
        
    def on_model_load_progress(self, message):
        """Handle model loading progress messages."""
        self.console_output.log_info(message)
        
    def on_model_load_complete(self, generator_wrapper):
        """Handle model loading completion."""
        self.generator = generator_wrapper
        self.console_output.log_success("Generator initialized successfully!")
        self.console_output.log_info("Ready to generate images.")
        self.prompt_input.set_enabled(True)
        self.prompt_input.generate_button.setText("Generate")
        
    def on_model_load_error(self, error_message):
        """Handle model loading error."""
        self.console_output.log_error(error_message)
        self.console_output.log_warning("Running in demo mode - click Generate to see a test pattern.")
        self.generator = None
        self.prompt_input.set_enabled(True)
        self.prompt_input.generate_button.setText("Generate")
        
    def on_generate(self, prompt, settings):
        """Handle generate button click."""
        if not prompt:
            self.console_output.log_warning("Please enter a prompt first.")
            return
            
        self.console_output.clear()
        self.console_output.log_info(f"Starting generation...")
        self.console_output.log_info(f"Prompt: {prompt}")
        self.console_output.log_info(f"Steps: {settings['num_inference_steps']}, Guidance: {settings['guidance_scale']}")
        
        self.prompt_input.set_enabled(False)
        
        if self.generator:
            # Run generation in background thread
            self.generation_thread = GenerationThread(self.generator, prompt, settings)
            self.generation_thread.progress.connect(self.on_generation_progress)
            self.generation_thread.finished.connect(self.on_generation_complete)
            self.generation_thread.error.connect(self.on_generation_error)
            self.generation_thread.start()
        else:
            # Demo mode: create a test pattern
            self.console_output.log_warning("Generator not available - using demo mode")
            self.create_demo_image()
            self.prompt_input.set_enabled(True)
            
    def on_generation_progress(self, step, total, message):
        """Update progress during generation."""
        self.console_output.log_progress(step, total, message)
        
    def on_generation_complete(self, image):
        """Handle generation completion."""
        self.current_image = image
        self.console_output.log_success("Image generation complete!")
        
        # Display the generated image
        self.image_preview.load_image_from_pil(image)
        
        # Update slider ranges based on image preview size
        max_dim = min(self.image_preview.width(), self.image_preview.height())
        self.prompt_input.update_slider_ranges(self.image_preview.width(), self.image_preview.height(), max_dim)
        
        # Sync sliders with initial selection position (rotation is in perspective now)
        rect = self.image_preview.selection_overlay.get_selection()
        self.prompt_input.set_selection_values(rect.x(), rect.y(), rect.width())
        
        # Get initial selection
        selection = self.image_preview.get_selected_region()
        if selection:
            self.update_texture_displays(selection)
            
        self.prompt_input.set_enabled(True)
        
    def on_generation_error(self, error_message):
        """Handle generation error."""
        self.console_output.log_error(f"Generation failed: {error_message}")
        self.prompt_input.set_enabled(True)
        
    def on_selection_changed(self, selection_image):
        """Handle selection box change."""
        if selection_image:
            # Send to texture adjustments panel (which will emit adjusted version)
            self.texture_adjustments.set_image(selection_image)
            
        # Sync sliders with current selection box position (no rotation - that's in perspective now)
        rect = self.image_preview.selection_overlay.get_selection()
        self.prompt_input.set_selection_values(rect.x(), rect.y(), rect.width())
    
    def on_adjustments_changed(self, adjusted_image):
        """Handle texture adjustment changes."""
        if adjusted_image:
            self.update_texture_displays(adjusted_image)
            
    def update_texture_displays(self, pil_image):
        """Update the tiled view and 3D cube with new texture."""
        self.texture_view.update_texture(pil_image)
        self.cube_viewer.update_texture(pil_image)
        
    def create_demo_image(self):
        """Create a demo image for testing without Stable Diffusion."""
        import numpy as np
        
        # Create a colorful test pattern
        size = 512
        img_array = np.zeros((size, size, 3), dtype=np.uint8)
        
        for i in range(size):
            for j in range(size):
                # Create a gradient pattern
                img_array[i, j, 0] = int((i / size) * 255)  # Red
                img_array[i, j, 1] = int((j / size) * 255)  # Green
                img_array[i, j, 2] = int(((i + j) / (2 * size)) * 255)  # Blue
                
        # Add some noise for texture
        noise = np.random.randint(0, 30, (size, size, 3), dtype=np.uint8)
        img_array = np.clip(img_array.astype(np.int16) + noise - 15, 0, 255).astype(np.uint8)
        
        demo_image = Image.fromarray(img_array, 'RGB')
        self.on_generation_complete(demo_image)
        
    def closeEvent(self, event):
        """Handle window close."""
        self.console_output.close()
        if self.model_load_thread and self.model_load_thread.isRunning():
            self.model_load_thread.terminate()
            self.model_load_thread.wait()
        if self.generation_thread and self.generation_thread.isRunning():
            self.generation_thread.terminate()
            self.generation_thread.wait()
        event.accept()


if __name__ == "__main__":
    app = QApplication([])
    window = MainWindow()
    window.show()
    app.exec_()