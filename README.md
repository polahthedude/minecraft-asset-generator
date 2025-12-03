# Minecraft Asset Generator Powered by AI

This project provides a tool for generating Minecraft assets using Stable Diffusion. The main program utilizes an untrained Stable Diffusion 1.5 model to create images, with the option to fine-tune the model for improved results.

## Project Structure

The project is organized as follows:

```
minecraft-asset-generator
├── src
│   ├── app.py                     # Main entry point of the application
│   ├── gui                        # GUI components
│   │   ├── __init__.py
│   │   ├── main_window.py         # Main window layout and components
│   │   ├── prompt_input.py        # User input handling for prompts
│   │   ├── console_output.py      # Console output for progress messages
│   │   ├── image_preview.py       # Display generated images
│   │   ├── texture_tiled_view.py  # Visualize texture maps
│   │   └── cube_3d_viewer.py     # 3D cube viewer for textures
│   ├── generation                 # Image generation components
│   │   ├── __init__.py
│   │   ├── stable_diffusion.py    # Handles image generation with Stable Diffusion
│   │   ├── image_processor.py     # Processes images for display
│   │   └── texture_converter.py    # Converts images to texture maps
│   ├── rendering                  # Rendering components
│   │   ├── __init__.py
│   │   ├── opengl_cube.py         # Manages OpenGL context and cube rendering
│   │   └── texture_mapper.py      # Maps textures onto the 3D cube
│   ├── utils                      # Utility functions and classes
│   │   ├── __init__.py
│   │   ├── logger.py              # Logging functionality
│   │   └── config.py              # Configuration management
│   └── models                     # Model definitions
│       └── __init__.py
├── assets                         # Asset files
│   └── shaders                    # Shader files for rendering
│       ├── vertex.glsl           # Vertex shader code
│       └── fragment.glsl         # Fragment shader code
├── scripts                        # Scripts for various tasks
│   └── fine_tune.py              # Fine-tuning script for Stable Diffusion
├── requirements.txt              # Project dependencies
├── pyproject.toml                # Project configuration
└── README.md                     # Project documentation
```

## Model Fine-Tuning

While we aimed to deploy a fully fine-tuned model with SafeTensors weights, the fine-tuning process proved to be challenging. It requires significant computational resources, including a GPU with at least 16 GB VRAM and 32 GB system RAM. The official fine-tuning script can be found in `scripts/fine_tune.py`.

## Inference and Image Modification

The primary workflow involves running inference and applying post-generation image modifications. Image generation can be performed on either CPU or GPU, with expected results.

## Usage

To run the application, execute the following command:

```
python src/app.py
```

This will launch the GUI, allowing you to input prompts, generate images, and view the results in a 3D environment.