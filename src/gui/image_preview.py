from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QSizePolicy
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QTransform, QPolygonF
from PyQt5.QtCore import Qt, QRect, QPoint, QPointF, pyqtSignal
from PIL import Image
import numpy as np
import math


class SelectionBox(QWidget):
    """A movable, resizable selection box overlay."""
    selection_changed = pyqtSignal(QRect)  # rect only (rotation moved to perspective)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, False)
        
        self.selection_rect = QRect(50, 50, 100, 100)
        self.dragging = False
        self.resizing = False
        self.drag_start = QPoint()
        self.resize_handle_size = 10
        self.min_size = 16
        
    def paintEvent(self, event):
        painter = QPainter(self)
        
        # Draw semi-transparent overlay outside selection
        overlay_color = QColor(0, 0, 0, 100)
        painter.fillRect(self.rect(), overlay_color)
        
        # Clear the selection area (make it transparent)
        painter.setCompositionMode(QPainter.CompositionMode_Clear)
        painter.fillRect(self.selection_rect, Qt.transparent)
        
        # Draw selection border
        painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
        pen = QPen(QColor(0, 255, 0), 2)
        painter.setPen(pen)
        painter.drawRect(self.selection_rect)
        
        # Draw resize handle
        handle_rect = self.get_resize_handle()
        painter.fillRect(handle_rect, QColor(0, 255, 0))
        
    def get_resize_handle(self):
        """Get the resize handle rectangle at bottom-right corner."""
        return QRect(
            self.selection_rect.right() - self.resize_handle_size,
            self.selection_rect.bottom() - self.resize_handle_size,
            self.resize_handle_size,
            self.resize_handle_size
        )
        
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            handle = self.get_resize_handle()
            if handle.contains(event.pos()):
                self.resizing = True
                self.drag_start = event.pos()
            elif self.selection_rect.contains(event.pos()):
                self.dragging = True
                self.drag_start = event.pos() - self.selection_rect.topLeft()
                
    def mouseMoveEvent(self, event):
        if self.dragging:
            new_pos = event.pos() - self.drag_start
            # Constrain to widget bounds
            new_pos.setX(max(0, min(new_pos.x(), self.width() - self.selection_rect.width())))
            new_pos.setY(max(0, min(new_pos.y(), self.height() - self.selection_rect.height())))
            self.selection_rect.moveTo(new_pos)
            self.update()
            self.selection_changed.emit(self.selection_rect)
        elif self.resizing:
            delta = event.pos() - self.drag_start
            new_width = max(self.min_size, self.selection_rect.width() + delta.x())
            new_height = max(self.min_size, self.selection_rect.height() + delta.y())
            
            # Keep it square for textures
            size = min(new_width, new_height)
            
            # Constrain to widget bounds
            max_width = self.width() - self.selection_rect.x()
            max_height = self.height() - self.selection_rect.y()
            size = min(size, max_width, max_height)
            
            self.selection_rect.setWidth(int(size))
            self.selection_rect.setHeight(int(size))
            self.drag_start = event.pos()
            self.update()
            self.selection_changed.emit(self.selection_rect)
            
    def mouseReleaseEvent(self, event):
        self.dragging = False
        self.resizing = False
        self.selection_changed.emit(self.selection_rect)
        
    def get_selection(self):
        return self.selection_rect
    
    def set_selection(self, rect, emit_signal=True):
        self.selection_rect = rect
        self.update()
        if emit_signal:
            self.selection_changed.emit(self.selection_rect)


class ImagePreview(QWidget):
    """Widget for displaying generated image with movable selection box."""
    selection_changed = pyqtSignal(object)  # Emits PIL Image of selection
    
    def __init__(self):
        super().__init__()
        self.original_pil_image = None  # Store original unmodified image
        self.pil_image = None  # Current displayed image (with perspective applied)
        self.display_scale = 1.0
        # Perspective transform values
        self.h_perspective = 0
        self.v_perspective = 0
        self.h_skew = 0
        self.v_skew = 0
        self.image_rotation = 0  # Rotation for the generated image
        self.initUI()

    def initUI(self):
        self.setMinimumSize(400, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        # Container for image and selection overlay
        self.image_container = QWidget()
        self.image_container.setStyleSheet("background-color: #2a2a2a;")
        self.layout.addWidget(self.image_container)
        
        # Image label
        self.image_label = QLabel(self.image_container)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setText("Raw Generated Image\n\nGenerate an image to see it here")
        self.image_label.setStyleSheet("color: #888; font-size: 14px;")
        
        # Selection overlay
        self.selection_overlay = SelectionBox(self.image_container)
        self.selection_overlay.selection_changed.connect(self.on_selection_changed)
        self.selection_overlay.hide()
        
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.image_container.setGeometry(0, 0, self.width(), self.height())
        self.image_label.setGeometry(0, 0, self.width(), self.height())
        self.selection_overlay.setGeometry(0, 0, self.width(), self.height())
        
        if self.pil_image:
            self.update_display()
    
    def load_image_from_pil(self, pil_image):
        """Load image from PIL Image object."""
        self.original_pil_image = pil_image.convert('RGBA')
        self.apply_perspective_transform()
        self.selection_overlay.show()
        
        # Initialize selection in center
        center_x = self.width() // 2 - 50
        center_y = self.height() // 2 - 50
        self.selection_overlay.set_selection(QRect(center_x, center_y, 100, 100))
    
    def set_perspective(self, h_persp, v_persp, h_skew, v_skew, rotation=0):
        """Set perspective transform values and update display."""
        self.h_perspective = h_persp
        self.v_perspective = v_persp
        self.h_skew = h_skew
        self.v_skew = v_skew
        self.image_rotation = rotation
        self.apply_perspective_transform()
        # Emit selection changed to update texture displays
        if self.pil_image:
            selection_image = self.get_selected_region()
            if selection_image:
                self.selection_changed.emit(selection_image)
    
    def apply_perspective_transform(self):
        """Apply perspective transform and rotation to the original image."""
        if self.original_pil_image is None:
            return
        
        img = self.original_pil_image.copy()
        
        # Apply rotation first if non-zero
        if self.image_rotation != 0:
            img = self._rotate_image(img, self.image_rotation)
        
        # Apply perspective if any values are non-zero
        if self.h_perspective != 0 or self.v_perspective != 0 or self.h_skew != 0 or self.v_skew != 0:
            img = self._perspective_transform(img, self.h_perspective, self.v_perspective, 
                                               self.h_skew, self.v_skew)
        
        self.pil_image = img
        self.update_display()
    
    def _rotate_image(self, img, angle):
        """Rotate image and crop to inscribed square to avoid black corners."""
        import math
        
        if angle == 0:
            return img
        
        # Rotate with expand to avoid cutting corners
        rotated = img.rotate(-angle, Image.BICUBIC, expand=True)
        
        # Calculate the largest inscribed square
        w, h = rotated.size
        orig_w, orig_h = img.size
        
        # For the inscribed square calculation, we need to find the largest square
        # that fits inside the rotated rectangle without any black corners
        angle_rad = math.radians(abs(angle % 90))  # Normalize to 0-90 range
        if angle_rad > math.pi / 4:  # If > 45 degrees, use complementary angle
            angle_rad = math.pi / 2 - angle_rad
        
        # The inscribed square size formula
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        
        # Calculate maximum inscribed square size
        if cos_a + sin_a > 0:
            new_size = int(min(orig_w, orig_h) / (cos_a + sin_a))
        else:
            new_size = min(w, h)
        
        # Center crop
        left = (w - new_size) // 2
        top = (h - new_size) // 2
        right = left + new_size
        bottom = top + new_size
        
        return rotated.crop((left, top, right, bottom))
    
    def _perspective_transform(self, img, h_persp, v_persp, h_skew, v_skew):
        """Apply perspective and skew transformations to image."""
        import math
        
        # Convert to RGB for transform if needed
        mode = img.mode
        if mode == 'RGBA':
            # Split into RGB and Alpha
            r, g, b, a = img.split()
            rgb_img = Image.merge('RGB', (r, g, b))
        else:
            rgb_img = img
            a = None
        
        width, height = rgb_img.size
        
        # Calculate perspective coefficients
        h_offset = h_persp * width / 200
        v_offset = v_persp * height / 200
        h_skew_offset = math.tan(math.radians(h_skew)) * height / 2
        v_skew_offset = math.tan(math.radians(v_skew)) * width / 2
        
        # Source points (original corners)
        src_points = [
            (0, 0),
            (width, 0),
            (width, height),
            (0, height)
        ]
        
        # Destination points with transforms applied
        dst_points = [
            (0 + h_skew_offset + (h_offset if h_persp > 0 else 0),
             0 + v_skew_offset + (v_offset if v_persp > 0 else 0)),
            (width + h_skew_offset - (h_offset if h_persp < 0 else 0),
             0 - v_skew_offset + (v_offset if v_persp > 0 else 0)),
            (width - h_skew_offset - (h_offset if h_persp < 0 else 0),
             height - v_skew_offset - (v_offset if v_persp < 0 else 0)),
            (0 - h_skew_offset + (h_offset if h_persp > 0 else 0),
             height + v_skew_offset - (v_offset if v_persp < 0 else 0))
        ]
        
        # Calculate perspective transform coefficients
        coeffs = self._find_perspective_coeffs(dst_points, src_points)
        
        # Apply the transform
        rgb_img = rgb_img.transform((width, height), Image.PERSPECTIVE, coeffs, Image.BICUBIC)
        
        # Recombine with alpha if needed
        if a is not None:
            a = a.transform((width, height), Image.PERSPECTIVE, coeffs, Image.BICUBIC)
            r, g, b = rgb_img.split()
            img = Image.merge('RGBA', (r, g, b, a))
        else:
            img = rgb_img
        
        return img
    
    def _find_perspective_coeffs(self, target_coords, source_coords):
        """Find coefficients for perspective transformation."""
        matrix = []
        for s, t in zip(source_coords, target_coords):
            matrix.append([t[0], t[1], 1, 0, 0, 0, -s[0]*t[0], -s[0]*t[1]])
            matrix.append([0, 0, 0, t[0], t[1], 1, -s[1]*t[0], -s[1]*t[1]])
        
        A = np.array(matrix, dtype=np.float64)
        B = np.array([s for pair in source_coords for s in pair], dtype=np.float64)
        
        try:
            coeffs = np.linalg.solve(A, B)
            return tuple(coeffs)
        except np.linalg.LinAlgError:
            return (1, 0, 0, 0, 1, 0, 0, 0)
        
    def update_display(self):
        """Update the displayed image, scaling to fit."""
        if not self.pil_image:
            return
            
        # Convert PIL to QPixmap
        img_array = np.array(self.pil_image)
        height, width, channels = img_array.shape
        bytes_per_line = channels * width
        
        qimg = QImage(img_array.data, width, height, bytes_per_line, QImage.Format_RGBA8888)
        pixmap = QPixmap.fromImage(qimg)
        
        # Scale to fit widget while maintaining aspect ratio
        scaled_pixmap = pixmap.scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.display_scale = scaled_pixmap.width() / width
        self.image_label.setPixmap(scaled_pixmap)
        
    def on_selection_changed(self, rect):
        """Handle selection box change."""
        if self.pil_image:
            selection_image = self.get_selected_region()
            if selection_image:
                self.selection_changed.emit(selection_image)
    
    def get_selected_region(self):
        """Extract the selected region from the original image."""
        if not self.pil_image:
            return None
            
        rect = self.selection_overlay.get_selection()
        
        # Calculate the offset of the displayed image within the label
        pixmap = self.image_label.pixmap()
        if not pixmap:
            return None
            
        label_width = self.image_label.width()
        label_height = self.image_label.height()
        pixmap_width = pixmap.width()
        pixmap_height = pixmap.height()
        
        offset_x = (label_width - pixmap_width) // 2
        offset_y = (label_height - pixmap_height) // 2
        
        # Convert selection rect to image coordinates
        img_x = int((rect.x() - offset_x) / self.display_scale)
        img_y = int((rect.y() - offset_y) / self.display_scale)
        img_w = int(rect.width() / self.display_scale)
        img_h = int(rect.height() / self.display_scale)
        
        # Clamp to image bounds
        img_x = max(0, min(img_x, self.pil_image.width - 1))
        img_y = max(0, min(img_y, self.pil_image.height - 1))
        img_w = min(img_w, self.pil_image.width - img_x)
        img_h = min(img_h, self.pil_image.height - img_y)
        
        if img_w <= 0 or img_h <= 0:
            return None
            
        # Crop the region (rotation is already applied to the whole image)
        cropped = self.pil_image.crop((img_x, img_y, img_x + img_w, img_y + img_h))
        
        return cropped
    
    def clear_image(self):
        self.original_pil_image = None
        self.pil_image = None
        self.image_label.clear()
        self.image_label.setText("Raw Generated Image\n\nGenerate an image to see it here")
        self.selection_overlay.hide()