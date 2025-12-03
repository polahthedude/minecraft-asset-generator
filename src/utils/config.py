class Config:
    def __init__(self):
        self.settings = {
            "image_width": 512,
            "image_height": 512,
            "num_images": 1,
            "model_path": "path/to/stable_diffusion_model",
            "output_path": "path/to/output/images",
            "texture_format": "png",
            "use_cuda": True,
            "log_level": "INFO"
        }

    def get_setting(self, key):
        return self.settings.get(key, None)

    def set_setting(self, key, value):
        if key in self.settings:
            self.settings[key] = value
        else:
            raise KeyError(f"Setting '{key}' does not exist.")

    def save_settings(self, file_path):
        import json
        with open(file_path, 'w') as f:
            json.dump(self.settings, f, indent=4)

    def load_settings(self, file_path):
        import json
        with open(file_path, 'r') as f:
            self.settings = json.load(f)