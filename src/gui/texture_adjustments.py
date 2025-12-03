from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                             QSlider, QSpinBox, QGroupBox, QFormLayout,
                             QPushButton, QFileDialog)
from PyQt5.QtCore import pyqtSignal, Qt
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np


class TextureAdjustments(QWidget):
    """Widget for adjusting texture properties like hue, saturation, etc."""
    adjustments_changed = pyqtSignal(object)  # Emits adjusted PIL Image
    
    def __init__(self):
        super().__init__()
        self.original_image = None
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        
        # Title
        title = QLabel("Texture Adjustments")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title)
        
        # Adjustments group
        adjustments_group = QGroupBox("Image Adjustments")
        form_layout = QFormLayout()
        form_layout.setSpacing(8)
        
        # Hue slider (-180 to 180)
        hue_layout = QHBoxLayout()
        self.hue_slider = QSlider(Qt.Horizontal)
        self.hue_slider.setRange(-180, 180)
        self.hue_slider.setValue(0)
        self.hue_slider.setToolTip("Shift the hue of all colors")
        self.hue_slider.valueChanged.connect(self.on_adjustment_changed)
        self.hue_spin = QSpinBox()
        self.hue_spin.setRange(-180, 180)
        self.hue_spin.setValue(0)
        self.hue_spin.valueChanged.connect(lambda v: self.hue_slider.setValue(v))
        self.hue_slider.valueChanged.connect(lambda v: self.hue_spin.setValue(v))
        hue_layout.addWidget(self.hue_slider)
        hue_layout.addWidget(self.hue_spin)
        form_layout.addRow("Hue:", hue_layout)
        
        # Saturation slider (0 to 200, 100 = normal)
        sat_layout = QHBoxLayout()
        self.saturation_slider = QSlider(Qt.Horizontal)
        self.saturation_slider.setRange(0, 200)
        self.saturation_slider.setValue(100)
        self.saturation_slider.setToolTip("Adjust color saturation (100 = normal)")
        self.saturation_slider.valueChanged.connect(self.on_adjustment_changed)
        self.saturation_spin = QSpinBox()
        self.saturation_spin.setRange(0, 200)
        self.saturation_spin.setValue(100)
        self.saturation_spin.valueChanged.connect(lambda v: self.saturation_slider.setValue(v))
        self.saturation_slider.valueChanged.connect(lambda v: self.saturation_spin.setValue(v))
        sat_layout.addWidget(self.saturation_slider)
        sat_layout.addWidget(self.saturation_spin)
        form_layout.addRow("Saturation:", sat_layout)
        
        # Brightness slider (0 to 200, 100 = normal)
        bright_layout = QHBoxLayout()
        self.brightness_slider = QSlider(Qt.Horizontal)
        self.brightness_slider.setRange(0, 200)
        self.brightness_slider.setValue(100)
        self.brightness_slider.setToolTip("Adjust brightness (100 = normal)")
        self.brightness_slider.valueChanged.connect(self.on_adjustment_changed)
        self.brightness_spin = QSpinBox()
        self.brightness_spin.setRange(0, 200)
        self.brightness_spin.setValue(100)
        self.brightness_spin.valueChanged.connect(lambda v: self.brightness_slider.setValue(v))
        self.brightness_slider.valueChanged.connect(lambda v: self.brightness_spin.setValue(v))
        bright_layout.addWidget(self.brightness_slider)
        bright_layout.addWidget(self.brightness_spin)
        form_layout.addRow("Brightness:", bright_layout)
        
        # Contrast slider (0 to 200, 100 = normal)
        contrast_layout = QHBoxLayout()
        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setRange(0, 200)
        self.contrast_slider.setValue(100)
        self.contrast_slider.setToolTip("Adjust contrast (100 = normal)")
        self.contrast_slider.valueChanged.connect(self.on_adjustment_changed)
        self.contrast_spin = QSpinBox()
        self.contrast_spin.setRange(0, 200)
        self.contrast_spin.setValue(100)
        self.contrast_spin.valueChanged.connect(lambda v: self.contrast_slider.setValue(v))
        self.contrast_slider.valueChanged.connect(lambda v: self.contrast_spin.setValue(v))
        contrast_layout.addWidget(self.contrast_slider)
        contrast_layout.addWidget(self.contrast_spin)
        form_layout.addRow("Contrast:", contrast_layout)
        
        # Sharpness/Denoise slider (-100 to 100, negative = blur/denoise, positive = sharpen)
        denoise_layout = QHBoxLayout()
        self.denoise_slider = QSlider(Qt.Horizontal)
        self.denoise_slider.setRange(-100, 100)
        self.denoise_slider.setValue(0)
        self.denoise_slider.setToolTip("Negative = denoise/blur, Positive = sharpen")
        self.denoise_slider.valueChanged.connect(self.on_adjustment_changed)
        self.denoise_spin = QSpinBox()
        self.denoise_spin.setRange(-100, 100)
        self.denoise_spin.setValue(0)
        self.denoise_spin.valueChanged.connect(lambda v: self.denoise_slider.setValue(v))
        self.denoise_slider.valueChanged.connect(lambda v: self.denoise_spin.setValue(v))
        denoise_layout.addWidget(self.denoise_slider)
        denoise_layout.addWidget(self.denoise_spin)
        form_layout.addRow("Sharpness:", denoise_layout)
        
        # Gaussian blur slider (0 to 20)
        blur_layout = QHBoxLayout()
        self.blur_slider = QSlider(Qt.Horizontal)
        self.blur_slider.setRange(0, 20)
        self.blur_slider.setValue(0)
        self.blur_slider.setToolTip("Gaussian blur radius (0 = no blur)")
        self.blur_slider.valueChanged.connect(self.on_adjustment_changed)
        self.blur_spin = QSpinBox()
        self.blur_spin.setRange(0, 20)
        self.blur_spin.setValue(0)
        self.blur_spin.valueChanged.connect(lambda v: self.blur_slider.setValue(v))
        self.blur_slider.valueChanged.connect(lambda v: self.blur_spin.setValue(v))
        blur_layout.addWidget(self.blur_slider)
        blur_layout.addWidget(self.blur_spin)
        form_layout.addRow("Blur:", blur_layout)
        
        adjustments_group.setLayout(form_layout)
        layout.addWidget(adjustments_group)
        
        # Reset button
        self.reset_button = QPushButton("Reset All")
        self.reset_button.clicked.connect(self.reset_adjustments)
        self.reset_button.setStyleSheet("""
            QPushButton {
                background-color: #607D8B;
                color: white;
                font-weight: bold;
                border: none;
                border-radius: 4px;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #546E7A;
            }
        """)
        layout.addWidget(self.reset_button)
        
        # Save texture button
        self.save_button = QPushButton("Save Texture")
        self.save_button.clicked.connect(self.save_texture)
        self.save_button.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-weight: bold;
                border: none;
                border-radius: 4px;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        layout.addWidget(self.save_button)
        
        # Store the current adjusted image for saving
        self.current_adjusted_image = None
        
        # Add stretch to push everything to top
        layout.addStretch()
        
    def set_image(self, pil_image):
        """Set the original image to adjust."""
        self.original_image = pil_image.copy() if pil_image else None
        self.apply_adjustments()
        
    def reset_adjustments(self):
        """Reset all adjustments to default values."""
        # Block signals to prevent multiple updates
        for slider in [self.hue_slider, self.saturation_slider, self.brightness_slider,
                       self.contrast_slider, self.denoise_slider, self.blur_slider]:
            slider.blockSignals(True)
            
        self.hue_slider.setValue(0)
        self.hue_spin.setValue(0)
        self.saturation_slider.setValue(100)
        self.saturation_spin.setValue(100)
        self.brightness_slider.setValue(100)
        self.brightness_spin.setValue(100)
        self.contrast_slider.setValue(100)
        self.contrast_spin.setValue(100)
        self.denoise_slider.setValue(0)
        self.denoise_spin.setValue(0)
        self.blur_slider.setValue(0)
        self.blur_spin.setValue(0)
        
        for slider in [self.hue_slider, self.saturation_slider, self.brightness_slider,
                       self.contrast_slider, self.denoise_slider, self.blur_slider]:
            slider.blockSignals(False)
            
        self.apply_adjustments()
        
    def on_adjustment_changed(self):
        """Handle any slider change."""
        self.apply_adjustments()
        
    def apply_adjustments(self):
        """Apply all adjustments to the original image."""
        if self.original_image is None:
            return
            
        img = self.original_image.copy()
        
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Apply hue shift
        hue_shift = self.hue_slider.value()
        if hue_shift != 0:
            img = self.shift_hue(img, hue_shift)
        
        # Apply saturation
        saturation = self.saturation_slider.value() / 100.0
        if saturation != 1.0:
            enhancer = ImageEnhance.Color(img)
            img = enhancer.enhance(saturation)
        
        # Apply brightness
        brightness = self.brightness_slider.value() / 100.0
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(brightness)
        
        # Apply contrast
        contrast = self.contrast_slider.value() / 100.0
        if contrast != 1.0:
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(contrast)
        
        # Apply sharpness/denoise
        sharpness = self.denoise_slider.value()
        if sharpness != 0:
            if sharpness < 0:
                # Blur/denoise - apply multiple times for stronger effect
                blur_amount = abs(sharpness) / 100.0
                for _ in range(int(blur_amount * 3) + 1):
                    img = img.filter(ImageFilter.SMOOTH)
            else:
                # Sharpen
                sharpness_factor = 1.0 + (sharpness / 50.0)
                enhancer = ImageEnhance.Sharpness(img)
                img = enhancer.enhance(sharpness_factor)
        
        # Apply Gaussian blur
        blur_radius = self.blur_slider.value()
        if blur_radius > 0:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        
        # Store for saving
        self.current_adjusted_image = img
        
        self.adjustments_changed.emit(img)
    
    def save_texture(self):
        """Save the current adjusted texture to a file."""
        if self.current_adjusted_image is None:
            return
            
        # Open file dialog
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Texture",
            "texture.png",
            "PNG Files (*.png);;JPEG Files (*.jpg *.jpeg);;All Files (*)"
        )
        
        if file_path:
            # Resize to 16x16 for Minecraft texture
            texture_16x16 = self.current_adjusted_image.resize((16, 16), Image.NEAREST)
            texture_16x16.save(file_path)
        
    def shift_hue(self, img, degrees):
        """Shift the hue of an image by the given degrees."""
        # Convert to HSV
        img_array = np.array(img)
        
        # Convert RGB to HSV
        from colorsys import rgb_to_hsv, hsv_to_rgb
        
        height, width = img_array.shape[:2]
        result = np.zeros_like(img_array)
        
        for y in range(height):
            for x in range(width):
                r, g, b = img_array[y, x, :3] / 255.0
                h, s, v = rgb_to_hsv(r, g, b)
                
                # Shift hue
                h = (h + degrees / 360.0) % 1.0
                
                # Convert back to RGB
                r, g, b = hsv_to_rgb(h, s, v)
                result[y, x, 0] = int(r * 255)
                result[y, x, 1] = int(g * 255)
                result[y, x, 2] = int(b * 255)
                
        return Image.fromarray(result, 'RGB')
