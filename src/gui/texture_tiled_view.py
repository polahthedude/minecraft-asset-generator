from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QSizePolicy
from PyQt5.QtGui import QPixmap, QImage, QPainter
from PyQt5.QtCore import Qt
from PIL import Image
import numpy as np


class TextureTiledView(QWidget):
    """Widget to display a 5x5 tiled view of the 16x16 texture using nearest neighbor scaling."""
    
    def __init__(self):
        super().__init__()
        self.texture_image = None
        self.tile_count = 5
        self.tile_size = 16
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.initUI()

    def initUI(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        
        self.title_label = QLabel("Live 5x5 Tiled 16x16 pixel\nnearest neighbor render")
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet("color: #333; font-size: 11px; font-weight: bold;")
        layout.addWidget(self.title_label)
        
        self.texture_preview = QLabel()
        self.texture_preview.setAlignment(Qt.AlignCenter)
        self.texture_preview.setMinimumSize(200, 200)
        self.texture_preview.setStyleSheet("background-color: #3a3a3a; border: 1px solid #555;")
        self.texture_preview.setText("Tiled preview will appear here")
        layout.addWidget(self.texture_preview)

    def update_texture(self, pil_image):
        """Update the tiled view with a new texture image."""
        if pil_image is None:
            return
            
        self.texture_image = pil_image
        
        # Resize to 16x16 using nearest neighbor
        texture_16x16 = pil_image.resize((self.tile_size, self.tile_size), Image.NEAREST)
        
        # Create tiled image (5x5 grid)
        tiled_size = self.tile_size * self.tile_count
        tiled_image = Image.new('RGBA', (tiled_size, tiled_size))
        
        for row in range(self.tile_count):
            for col in range(self.tile_count):
                x = col * self.tile_size
                y = row * self.tile_size
                tiled_image.paste(texture_16x16, (x, y))
        
        # Scale up for display using nearest neighbor (pixelated look)
        display_size = min(self.texture_preview.width(), self.texture_preview.height()) - 10
        display_size = max(160, display_size)  # Minimum size
        
        scaled_image = tiled_image.resize((display_size, display_size), Image.NEAREST)
        
        # Convert to QPixmap
        img_array = np.array(scaled_image)
        height, width, channels = img_array.shape
        bytes_per_line = channels * width
        
        qimg = QImage(img_array.data, width, height, bytes_per_line, QImage.Format_RGBA8888)
        pixmap = QPixmap.fromImage(qimg)
        
        self.texture_preview.setPixmap(pixmap)
        
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.texture_image:
            self.update_texture(self.texture_image)

    def clear_texture(self):
        """Clear the texture display."""
        self.texture_image = None
        self.texture_preview.clear()
        self.texture_preview.setText("Tiled preview will appear here")