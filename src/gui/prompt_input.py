from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                             QLineEdit, QPushButton, QGroupBox, QSlider,
                             QSpinBox, QDoubleSpinBox, QFormLayout, QCheckBox)
from PyQt5.QtCore import pyqtSignal, Qt


class PromptInput(QWidget):
    """Widget for prompt input and generation controls."""
    generate_signal = pyqtSignal(str, dict)  # prompt, settings
    selection_transform_changed = pyqtSignal(int, int, int)  # x, y, size (no rotation)
    perspective_changed = pyqtSignal(int, int, int, int, int)  # h_persp, v_persp, h_skew, v_skew, rotation

    def __init__(self):
        super().__init__()
        self.init_ui()

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(5, 5, 5, 5)
        
        # Prompt input section
        prompt_layout = QHBoxLayout()
        
        self.prompt_input = QLineEdit()
        self.prompt_input.setPlaceholderText("Enter your prompt here (e.g., 'minecraft stone texture, pixelated')")
        self.prompt_input.setMinimumHeight(35)
        self.prompt_input.returnPressed.connect(self.on_generate)
        prompt_layout.addWidget(self.prompt_input)
        
        # Enhanced prompting checkbox
        self.enhance_prompt_checkbox = QCheckBox("Enhance")
        self.enhance_prompt_checkbox.setChecked(True)
        self.enhance_prompt_checkbox.setToolTip("Automatically add Minecraft-style keywords to improve texture generation")
        prompt_layout.addWidget(self.enhance_prompt_checkbox)
        
        self.generate_button = QPushButton("Generate")
        self.generate_button.setMinimumHeight(35)
        self.generate_button.setMinimumWidth(100)
        self.generate_button.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-weight: bold;
                border: none;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3d8b40;
            }
            QPushButton:disabled {
                background-color: #888;
            }
        """)
        self.generate_button.clicked.connect(self.on_generate)
        prompt_layout.addWidget(self.generate_button)
        
        main_layout.addLayout(prompt_layout)
        
        # Settings panels in horizontal layout
        settings_panels_layout = QHBoxLayout()
        
        # Diffuser settings section
        self.settings_group = QGroupBox("Diffuser Settings")
        settings_layout = QFormLayout()
        
        # Inference steps
        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(1, 100)
        self.steps_spin.setValue(20)
        self.steps_spin.setToolTip("Number of denoising steps (higher = better quality, slower)")
        settings_layout.addRow("Inference Steps:", self.steps_spin)
        
        # Guidance scale
        self.guidance_spin = QDoubleSpinBox()
        self.guidance_spin.setRange(1.0, 20.0)
        self.guidance_spin.setValue(7.5)
        self.guidance_spin.setSingleStep(0.5)
        self.guidance_spin.setToolTip("How closely to follow the prompt (higher = more literal)")
        settings_layout.addRow("Guidance Scale:", self.guidance_spin)
        
        # Image size
        self.size_spin = QSpinBox()
        self.size_spin.setRange(256, 1024)
        self.size_spin.setValue(512)
        self.size_spin.setSingleStep(64)
        self.size_spin.setToolTip("Output image size in pixels")
        settings_layout.addRow("Image Size:", self.size_spin)
        
        # Seed
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(-1, 2147483647)
        self.seed_spin.setValue(-1)
        self.seed_spin.setToolTip("Random seed (-1 for random)")
        settings_layout.addRow("Seed:", self.seed_spin)
        
        self.settings_group.setLayout(settings_layout)
        settings_panels_layout.addWidget(self.settings_group)
        
        # Selection Transform settings section
        self.transform_group = QGroupBox("Selection Transform")
        transform_layout = QFormLayout()
        
        # X position slider
        x_layout = QHBoxLayout()
        self.x_slider = QSlider(Qt.Horizontal)
        self.x_slider.setRange(0, 512)
        self.x_slider.setValue(50)
        self.x_slider.setToolTip("Selection box X position")
        self.x_slider.valueChanged.connect(self.on_transform_changed)
        self.x_spin = QSpinBox()
        self.x_spin.setRange(0, 512)
        self.x_spin.setValue(50)
        self.x_spin.valueChanged.connect(lambda v: self.x_slider.setValue(v))
        self.x_slider.valueChanged.connect(lambda v: self.x_spin.setValue(v))
        x_layout.addWidget(self.x_slider)
        x_layout.addWidget(self.x_spin)
        transform_layout.addRow("X Position:", x_layout)
        
        # Y position slider
        y_layout = QHBoxLayout()
        self.y_slider = QSlider(Qt.Horizontal)
        self.y_slider.setRange(0, 512)
        self.y_slider.setValue(50)
        self.y_slider.setToolTip("Selection box Y position")
        self.y_slider.valueChanged.connect(self.on_transform_changed)
        self.y_spin = QSpinBox()
        self.y_spin.setRange(0, 512)
        self.y_spin.setValue(50)
        self.y_spin.valueChanged.connect(lambda v: self.y_slider.setValue(v))
        self.y_slider.valueChanged.connect(lambda v: self.y_spin.setValue(v))
        y_layout.addWidget(self.y_slider)
        y_layout.addWidget(self.y_spin)
        transform_layout.addRow("Y Position:", y_layout)
        
        # Size slider
        size_layout = QHBoxLayout()
        self.selection_size_slider = QSlider(Qt.Horizontal)
        self.selection_size_slider.setRange(16, 256)
        self.selection_size_slider.setValue(100)
        self.selection_size_slider.setToolTip("Selection box size (square)")
        self.selection_size_slider.valueChanged.connect(self.on_transform_changed)
        self.selection_size_spin = QSpinBox()
        self.selection_size_spin.setRange(16, 256)
        self.selection_size_spin.setValue(100)
        self.selection_size_spin.valueChanged.connect(lambda v: self.selection_size_slider.setValue(v))
        self.selection_size_slider.valueChanged.connect(lambda v: self.selection_size_spin.setValue(v))
        size_layout.addWidget(self.selection_size_slider)
        size_layout.addWidget(self.selection_size_spin)
        transform_layout.addRow("Size:", size_layout)
        
        self.transform_group.setLayout(transform_layout)
        settings_panels_layout.addWidget(self.transform_group)
        
        # Perspective Morph settings section
        self.perspective_group = QGroupBox("Perspective Morph")
        persp_layout = QFormLayout()
        
        # Horizontal perspective (left-right)
        h_persp_layout = QHBoxLayout()
        self.h_perspective_slider = QSlider(Qt.Horizontal)
        self.h_perspective_slider.setRange(-50, 50)
        self.h_perspective_slider.setValue(0)
        self.h_perspective_slider.setToolTip("Horizontal perspective shift")
        self.h_perspective_slider.valueChanged.connect(self.on_perspective_changed)
        self.h_perspective_spin = QSpinBox()
        self.h_perspective_spin.setRange(-50, 50)
        self.h_perspective_spin.setValue(0)
        self.h_perspective_spin.valueChanged.connect(lambda v: self.h_perspective_slider.setValue(v))
        self.h_perspective_slider.valueChanged.connect(lambda v: self.h_perspective_spin.setValue(v))
        h_persp_layout.addWidget(self.h_perspective_slider)
        h_persp_layout.addWidget(self.h_perspective_spin)
        persp_layout.addRow("Left-Right:", h_persp_layout)
        
        # Vertical perspective (up-down)
        v_persp_layout = QHBoxLayout()
        self.v_perspective_slider = QSlider(Qt.Horizontal)
        self.v_perspective_slider.setRange(-50, 50)
        self.v_perspective_slider.setValue(0)
        self.v_perspective_slider.setToolTip("Vertical perspective shift")
        self.v_perspective_slider.valueChanged.connect(self.on_perspective_changed)
        self.v_perspective_spin = QSpinBox()
        self.v_perspective_spin.setRange(-50, 50)
        self.v_perspective_spin.setValue(0)
        self.v_perspective_spin.valueChanged.connect(lambda v: self.v_perspective_slider.setValue(v))
        self.v_perspective_slider.valueChanged.connect(lambda v: self.v_perspective_spin.setValue(v))
        v_persp_layout.addWidget(self.v_perspective_slider)
        v_persp_layout.addWidget(self.v_perspective_spin)
        persp_layout.addRow("Up-Down:", v_persp_layout)
        
        # Horizontal skew
        h_skew_layout = QHBoxLayout()
        self.h_skew_slider = QSlider(Qt.Horizontal)
        self.h_skew_slider.setRange(-45, 45)
        self.h_skew_slider.setValue(0)
        self.h_skew_slider.setToolTip("Horizontal skew angle")
        self.h_skew_slider.valueChanged.connect(self.on_perspective_changed)
        self.h_skew_spin = QSpinBox()
        self.h_skew_spin.setRange(-45, 45)
        self.h_skew_spin.setValue(0)
        self.h_skew_spin.setSuffix("°")
        self.h_skew_spin.valueChanged.connect(lambda v: self.h_skew_slider.setValue(v))
        self.h_skew_slider.valueChanged.connect(lambda v: self.h_skew_spin.setValue(v))
        h_skew_layout.addWidget(self.h_skew_slider)
        h_skew_layout.addWidget(self.h_skew_spin)
        persp_layout.addRow("H Skew:", h_skew_layout)
        
        # Vertical skew
        v_skew_layout = QHBoxLayout()
        self.v_skew_slider = QSlider(Qt.Horizontal)
        self.v_skew_slider.setRange(-45, 45)
        self.v_skew_slider.setValue(0)
        self.v_skew_slider.setToolTip("Vertical skew angle")
        self.v_skew_slider.valueChanged.connect(self.on_perspective_changed)
        self.v_skew_spin = QSpinBox()
        self.v_skew_spin.setRange(-45, 45)
        self.v_skew_spin.setValue(0)
        self.v_skew_spin.setSuffix("°")
        self.v_skew_spin.valueChanged.connect(lambda v: self.v_skew_slider.setValue(v))
        self.v_skew_slider.valueChanged.connect(lambda v: self.v_skew_spin.setValue(v))
        v_skew_layout.addWidget(self.v_skew_slider)
        v_skew_layout.addWidget(self.v_skew_spin)
        persp_layout.addRow("V Skew:", v_skew_layout)
        
        # Rotation slider (rotates the generated image)
        rotation_layout = QHBoxLayout()
        self.rotation_slider = QSlider(Qt.Horizontal)
        self.rotation_slider.setRange(0, 359)
        self.rotation_slider.setValue(0)
        self.rotation_slider.setToolTip("Rotate generated image (degrees)")
        self.rotation_slider.valueChanged.connect(self.on_perspective_changed)
        self.rotation_spin = QSpinBox()
        self.rotation_spin.setRange(0, 359)
        self.rotation_spin.setValue(0)
        self.rotation_spin.setSuffix("°")
        self.rotation_spin.valueChanged.connect(lambda v: self.rotation_slider.setValue(v))
        self.rotation_slider.valueChanged.connect(lambda v: self.rotation_spin.setValue(v))
        rotation_layout.addWidget(self.rotation_slider)
        rotation_layout.addWidget(self.rotation_spin)
        persp_layout.addRow("Rotation:", rotation_layout)
        
        self.perspective_group.setLayout(persp_layout)
        settings_panels_layout.addWidget(self.perspective_group)
        
        main_layout.addLayout(settings_panels_layout)

    def on_generate(self):
        prompt_text = self.prompt_input.text().strip()
        if prompt_text:
            settings = {
                'num_inference_steps': self.steps_spin.value(),
                'guidance_scale': self.guidance_spin.value(),
                'image_size': self.size_spin.value(),
                'seed': self.seed_spin.value(),
                'enhance_prompt': self.enhance_prompt_checkbox.isChecked()
            }
            self.generate_signal.emit(prompt_text, settings)
            
    def on_transform_changed(self):
        """Emit signal when selection transform changes."""
        x = self.x_slider.value()
        y = self.y_slider.value()
        size = self.selection_size_slider.value()
        self.selection_transform_changed.emit(x, y, size)
    
    def on_perspective_changed(self):
        """Emit signal when perspective transform changes."""
        h_persp = self.h_perspective_slider.value()
        v_persp = self.v_perspective_slider.value()
        h_skew = self.h_skew_slider.value()
        v_skew = self.v_skew_slider.value()
        rotation = self.rotation_slider.value()
        self.perspective_changed.emit(h_persp, v_persp, h_skew, v_skew, rotation)
        
    def set_selection_values(self, x, y, size):
        """Update the transform sliders from external source (e.g., mouse drag)."""
        # Block signals to prevent feedback loop
        self.x_slider.blockSignals(True)
        self.y_slider.blockSignals(True)
        self.selection_size_slider.blockSignals(True)
        self.x_spin.blockSignals(True)
        self.y_spin.blockSignals(True)
        self.selection_size_spin.blockSignals(True)
        
        self.x_slider.setValue(x)
        self.y_slider.setValue(y)
        self.selection_size_slider.setValue(size)
        self.x_spin.setValue(x)
        self.y_spin.setValue(y)
        self.selection_size_spin.setValue(size)
        
        self.x_slider.blockSignals(False)
        self.y_slider.blockSignals(False)
        self.selection_size_slider.blockSignals(False)
        self.x_spin.blockSignals(False)
        self.y_spin.blockSignals(False)
        self.selection_size_spin.blockSignals(False)
        
    def update_slider_ranges(self, max_x, max_y, max_size=256):
        """Update slider ranges based on image size."""
        self.x_slider.setRange(0, max(0, max_x))
        self.y_slider.setRange(0, max(0, max_y))
        self.x_spin.setRange(0, max(0, max_x))
        self.y_spin.setRange(0, max(0, max_y))
        self.selection_size_slider.setRange(16, max(16, max_size))
        self.selection_size_spin.setRange(16, max(16, max_size))
            
    def get_prompt(self):
        return self.prompt_input.text().strip()
    
    def get_settings(self):
        return {
            'num_inference_steps': self.steps_spin.value(),
            'guidance_scale': self.guidance_spin.value(),
            'image_size': self.size_spin.value(),
            'seed': self.seed_spin.value(),
            'enhance_prompt': self.enhance_prompt_checkbox.isChecked()
        }
    
    def set_enabled(self, enabled):
        """Enable or disable the input controls."""
        self.prompt_input.setEnabled(enabled)
        self.generate_button.setEnabled(enabled)
        self.enhance_prompt_checkbox.setEnabled(enabled)
        self.steps_spin.setEnabled(enabled)
        self.guidance_spin.setEnabled(enabled)
        self.size_spin.setEnabled(enabled)
        self.seed_spin.setEnabled(enabled)