# Minecraft Asset Generator Powered by AI

This project provides a tool for generating Minecraft assets using Stable Diffusion. The main program utilizes an untrained Stable Diffusion 1.5 model to create images, with the option to fine-tune the model for improved results.




## Inference and Image Modification

The primary workflow involves running inference and applying post-generation image modifications. Image generation defaults to CPU, which can take around **30 seconds** to **2 minutes** on *tested hardware* with the default inference steps set to 20.

GPU implementation requires different Python libraries, and depending on your setup you will need to tinker around with some things. Stable diffusion is already set up to use GPU first, but falls back to CPU because of the default libraries.

For more information on setting up GPU accellerated image generation, see official NVIDIA and AMD documentation below

**NVIDIA - CUDA:**

[NVIDIA CUDA Quick Start Guide](https://docs.nvidia.com/cuda/cuda-quick-start-guide/index.html)

[Pytorch Start Guide](https://pytorch.org/get-started/locally/)

**AMD - ROCm:**

[AMD ROCm Documentation](https://rocm.docs.amd.com/en/latest/)

[ROCm: Pytorch on Windows Preview Edition](https://www.amd.com/en/resources/support-articles/release-notes/RN-AMDGPU-WINDOWS-PYTORCH-PREVIEW.html)

## A Quick Note About Model Fine-Tuning

While we aimed to deploy a fully fine-tuned model with SafeTensors weights, the fine-tuning process proved to be challenging. It requires significant computational resources, including a GPU with at least **16 GB VRAM** and **32 GB system RAM**. The official fine-tuning script can be found in `scripts/fine_tune.py`.
## Usage

To run the application, first build the environment using the included script:

**Windows:**
    /setup.bat

**Linux:**
    /setup.sh

Then, you can run the program using:


**Windows:**
    /run.bat

**Linux:**
    /run.sh


This will launch the GUI, allowing you to input prompts, generate images, and view the results in a 3D environment.