from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSizePolicy, QOpenGLWidget, QComboBox
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage
from OpenGL.GL import *
from OpenGL.GLU import *
from PIL import Image
import numpy as np


class OpenGLCubeWidget(QOpenGLWidget):
    """OpenGL widget that renders a rotating textured block."""
    
    BLOCK_CUBE = 0
    BLOCK_SLAB = 1
    BLOCK_STAIRS = 2
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.angle_x = 25
        self.angle_y = 45
        self.texture_id = None
        self.texture_image = None
        self.auto_rotate = True
        self.block_type = self.BLOCK_CUBE
        
        # Animation timer
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.rotate)
        self.timer.start(16)  # ~60 FPS
        
        # Mouse interaction
        self.last_pos = None
        self.setMouseTracking(True)
        
    def initializeGL(self):
        """Initialize OpenGL settings."""
        glClearColor(0.15, 0.15, 0.15, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)
        
        # Set up lighting
        glLightfv(GL_LIGHT0, GL_POSITION, [1, 1, 1, 0])
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.3, 0.3, 0.3, 1])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.8, 0.8, 0.8, 1])
        
        # Create a default checkerboard texture
        self.create_default_texture()
        
    def create_default_texture(self):
        """Create a default checkerboard texture."""
        size = 16
        checker = np.zeros((size, size, 4), dtype=np.uint8)
        for i in range(size):
            for j in range(size):
                if (i + j) % 2 == 0:
                    checker[i, j] = [100, 100, 100, 255]
                else:
                    checker[i, j] = [150, 150, 150, 255]
        
        self.load_texture_from_array(checker)
        
    def load_texture_from_array(self, img_array):
        """Load texture from numpy array."""
        if self.texture_id:
            glDeleteTextures([self.texture_id])
            
        height, width = img_array.shape[:2]
        
        self.texture_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        
        # Use nearest neighbor filtering for pixelated Minecraft look
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
        
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, 
                     GL_RGBA, GL_UNSIGNED_BYTE, img_array)
        
    def load_texture_from_pil(self, pil_image):
        """Load texture from PIL Image."""
        if pil_image is None:
            return
            
        self.texture_image = pil_image
        
        # Resize to 16x16 for Minecraft texture look
        texture = pil_image.convert('RGBA').resize((16, 16), Image.NEAREST)
        img_array = np.array(texture)
        
        self.makeCurrent()
        self.load_texture_from_array(img_array)
        self.doneCurrent()
        self.update()
        
    def resizeGL(self, width, height):
        """Handle widget resize."""
        glViewport(0, 0, width, height)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        aspect = width / height if height > 0 else 1
        gluPerspective(45, aspect, 0.1, 50.0)
        glMatrixMode(GL_MODELVIEW)
        
    def paintGL(self):
        """Render the scene."""
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        
        # Position camera
        glTranslatef(0, 0, -4)
        glRotatef(self.angle_x, 1, 0, 0)
        glRotatef(self.angle_y, 0, 1, 0)
        
        # Bind texture
        if self.texture_id:
            glBindTexture(GL_TEXTURE_2D, self.texture_id)
        
        # Draw appropriate block type
        if self.block_type == self.BLOCK_SLAB:
            self.draw_slab()
        elif self.block_type == self.BLOCK_STAIRS:
            self.draw_stairs()
        else:
            self.draw_cube()
    
    def set_block_type(self, block_type):
        """Set the block type to render."""
        self.block_type = block_type
        self.update()
        
    def draw_cube(self):
        """Draw a textured cube."""
        glColor3f(1, 1, 1)
        
        glBegin(GL_QUADS)
        
        # Front face
        glNormal3f(0, 0, 1)
        glTexCoord2f(0, 1); glVertex3f(-1, -1, 1)
        glTexCoord2f(1, 1); glVertex3f(1, -1, 1)
        glTexCoord2f(1, 0); glVertex3f(1, 1, 1)
        glTexCoord2f(0, 0); glVertex3f(-1, 1, 1)
        
        # Back face
        glNormal3f(0, 0, -1)
        glTexCoord2f(1, 1); glVertex3f(-1, -1, -1)
        glTexCoord2f(1, 0); glVertex3f(-1, 1, -1)
        glTexCoord2f(0, 0); glVertex3f(1, 1, -1)
        glTexCoord2f(0, 1); glVertex3f(1, -1, -1)
        
        # Top face
        glNormal3f(0, 1, 0)
        glTexCoord2f(0, 0); glVertex3f(-1, 1, -1)
        glTexCoord2f(0, 1); glVertex3f(-1, 1, 1)
        glTexCoord2f(1, 1); glVertex3f(1, 1, 1)
        glTexCoord2f(1, 0); glVertex3f(1, 1, -1)
        
        # Bottom face
        glNormal3f(0, -1, 0)
        glTexCoord2f(0, 1); glVertex3f(-1, -1, -1)
        glTexCoord2f(1, 1); glVertex3f(1, -1, -1)
        glTexCoord2f(1, 0); glVertex3f(1, -1, 1)
        glTexCoord2f(0, 0); glVertex3f(-1, -1, 1)
        
        # Right face
        glNormal3f(1, 0, 0)
        glTexCoord2f(1, 1); glVertex3f(1, -1, -1)
        glTexCoord2f(1, 0); glVertex3f(1, 1, -1)
        glTexCoord2f(0, 0); glVertex3f(1, 1, 1)
        glTexCoord2f(0, 1); glVertex3f(1, -1, 1)
        
        # Left face
        glNormal3f(-1, 0, 0)
        glTexCoord2f(0, 1); glVertex3f(-1, -1, -1)
        glTexCoord2f(1, 1); glVertex3f(-1, -1, 1)
        glTexCoord2f(1, 0); glVertex3f(-1, 1, 1)
        glTexCoord2f(0, 0); glVertex3f(-1, 1, -1)
        
        glEnd()
        glEnable(GL_TEXTURE_2D)
    
    def draw_slab(self):
        """Draw a textured slab (half-height block)."""
        glColor3f(1, 1, 1)
        
        # Slab is half height: y goes from -1 to 0 instead of -1 to 1
        glBegin(GL_QUADS)
        
        # Front face (half height)
        glNormal3f(0, 0, 1)
        glTexCoord2f(0, 1); glVertex3f(-1, -1, 1)
        glTexCoord2f(1, 1); glVertex3f(1, -1, 1)
        glTexCoord2f(1, 0.5); glVertex3f(1, 0, 1)
        glTexCoord2f(0, 0.5); glVertex3f(-1, 0, 1)
        
        # Back face (half height)
        glNormal3f(0, 0, -1)
        glTexCoord2f(1, 1); glVertex3f(-1, -1, -1)
        glTexCoord2f(1, 0.5); glVertex3f(-1, 0, -1)
        glTexCoord2f(0, 0.5); glVertex3f(1, 0, -1)
        glTexCoord2f(0, 1); glVertex3f(1, -1, -1)
        
        # Top face (full texture on top)
        glNormal3f(0, 1, 0)
        glTexCoord2f(0, 0); glVertex3f(-1, 0, -1)
        glTexCoord2f(0, 1); glVertex3f(-1, 0, 1)
        glTexCoord2f(1, 1); glVertex3f(1, 0, 1)
        glTexCoord2f(1, 0); glVertex3f(1, 0, -1)
        
        # Bottom face
        glNormal3f(0, -1, 0)
        glTexCoord2f(0, 1); glVertex3f(-1, -1, -1)
        glTexCoord2f(1, 1); glVertex3f(1, -1, -1)
        glTexCoord2f(1, 0); glVertex3f(1, -1, 1)
        glTexCoord2f(0, 0); glVertex3f(-1, -1, 1)
        
        # Right face (half height)
        glNormal3f(1, 0, 0)
        glTexCoord2f(1, 1); glVertex3f(1, -1, -1)
        glTexCoord2f(1, 0.5); glVertex3f(1, 0, -1)
        glTexCoord2f(0, 0.5); glVertex3f(1, 0, 1)
        glTexCoord2f(0, 1); glVertex3f(1, -1, 1)
        
        # Left face (half height)
        glNormal3f(-1, 0, 0)
        glTexCoord2f(0, 1); glVertex3f(-1, -1, -1)
        glTexCoord2f(1, 1); glVertex3f(-1, -1, 1)
        glTexCoord2f(1, 0.5); glVertex3f(-1, 0, 1)
        glTexCoord2f(0, 0.5); glVertex3f(-1, 0, -1)
        
        glEnd()
        glEnable(GL_TEXTURE_2D)
    
    def draw_stairs(self):
        """Draw textured stairs (Minecraft-style stair block with step cutout)."""
        glColor3f(1, 1, 1)
        
        glBegin(GL_QUADS)
        
        # Minecraft stair: a full block with the back-top quarter removed
        # 
        # Side profile (looking at +X face):
        #      +--+
        #      |##|   <- top-front quadrant (solid)
        #   +--+##|   <- step surface at y=0
        #   |#####|   <- bottom half is solid full depth
        #   +-----+
        #   z: back=-1, front=1
        #   y: bottom=-1, top=1
        #
        # So we have:
        # - Full bottom (y: -1 to 0) across full depth (z: -1 to 1)
        # - Front-top (y: 0 to 1) only front half (z: 0 to 1)
        # - Back-top is empty (the step cutout)
        
        # === BACK FACE (bottom half only, since top-back is cut out) ===
        glNormal3f(0, 0, -1)
        glTexCoord2f(1, 1); glVertex3f(-1, -1, -1)
        glTexCoord2f(1, 0.5); glVertex3f(-1, 0, -1)
        glTexCoord2f(0, 0.5); glVertex3f(1, 0, -1)
        glTexCoord2f(0, 1); glVertex3f(1, -1, -1)
        
        # === FRONT FACE (full height) ===
        glNormal3f(0, 0, 1)
        glTexCoord2f(0, 1); glVertex3f(-1, -1, 1)
        glTexCoord2f(1, 1); glVertex3f(1, -1, 1)
        glTexCoord2f(1, 0); glVertex3f(1, 1, 1)
        glTexCoord2f(0, 0); glVertex3f(-1, 1, 1)
        
        # === TOP FACE of upper step (z: 0 to 1, y = 1) ===
        glNormal3f(0, 1, 0)
        glTexCoord2f(0, 0.5); glVertex3f(-1, 1, 0)
        glTexCoord2f(0, 1); glVertex3f(-1, 1, 1)
        glTexCoord2f(1, 1); glVertex3f(1, 1, 1)
        glTexCoord2f(1, 0.5); glVertex3f(1, 1, 0)
        
        # === TOP FACE of lower step / tread (z: -1 to 0, y = 0) ===
        glNormal3f(0, 1, 0)
        glTexCoord2f(0, 0); glVertex3f(-1, 0, -1)
        glTexCoord2f(0, 0.5); glVertex3f(-1, 0, 0)
        glTexCoord2f(1, 0.5); glVertex3f(1, 0, 0)
        glTexCoord2f(1, 0); glVertex3f(1, 0, -1)
        
        # === STEP RISER (vertical face of the step, at z=0, y: 0 to 1) ===
        glNormal3f(0, 0, -1)
        glTexCoord2f(1, 0.5); glVertex3f(-1, 0, 0)
        glTexCoord2f(1, 0); glVertex3f(-1, 1, 0)
        glTexCoord2f(0, 0); glVertex3f(1, 1, 0)
        glTexCoord2f(0, 0.5); glVertex3f(1, 0, 0)
        
        # === BOTTOM FACE (full depth) ===
        glNormal3f(0, -1, 0)
        glTexCoord2f(0, 0); glVertex3f(-1, -1, -1)
        glTexCoord2f(1, 0); glVertex3f(1, -1, -1)
        glTexCoord2f(1, 1); glVertex3f(1, -1, 1)
        glTexCoord2f(0, 1); glVertex3f(-1, -1, 1)
        
        # === RIGHT FACE (+X) - L-shaped ===
        # Bottom portion (y: -1 to 0, z: -1 to 1) - full depth, bottom half
        glNormal3f(1, 0, 0)
        glTexCoord2f(0, 1); glVertex3f(1, -1, -1)
        glTexCoord2f(0, 0.5); glVertex3f(1, 0, -1)
        glTexCoord2f(1, 0.5); glVertex3f(1, 0, 1)
        glTexCoord2f(1, 1); glVertex3f(1, -1, 1)
        
        # Top-front portion (y: 0 to 1, z: 0 to 1) - front half, top half
        glNormal3f(1, 0, 0)
        glTexCoord2f(0.5, 0.5); glVertex3f(1, 0, 0)
        glTexCoord2f(0.5, 0); glVertex3f(1, 1, 0)
        glTexCoord2f(1, 0); glVertex3f(1, 1, 1)
        glTexCoord2f(1, 0.5); glVertex3f(1, 0, 1)
        
        # === LEFT FACE (-X) - L-shaped ===
        # Bottom portion (y: -1 to 0, z: -1 to 1) - full depth, bottom half
        glNormal3f(-1, 0, 0)
        glTexCoord2f(0, 1); glVertex3f(-1, -1, 1)
        glTexCoord2f(0, 0.5); glVertex3f(-1, 0, 1)
        glTexCoord2f(1, 0.5); glVertex3f(-1, 0, -1)
        glTexCoord2f(1, 1); glVertex3f(-1, -1, -1)
        
        # Top-front portion (y: 0 to 1, z: 0 to 1) - front half, top half
        glNormal3f(-1, 0, 0)
        glTexCoord2f(0, 0.5); glVertex3f(-1, 0, 1)
        glTexCoord2f(0, 0); glVertex3f(-1, 1, 1)
        glTexCoord2f(0.5, 0); glVertex3f(-1, 1, 0)
        glTexCoord2f(0.5, 0.5); glVertex3f(-1, 0, 0)
        
        glEnd()
        glEnable(GL_TEXTURE_2D)
        
    def rotate(self):
        """Auto-rotate the cube."""
        if self.auto_rotate:
            self.angle_y += 0.5
            self.update()
            
    def mousePressEvent(self, event):
        """Handle mouse press for manual rotation."""
        self.last_pos = event.pos()
        self.auto_rotate = False
        
    def mouseMoveEvent(self, event):
        """Handle mouse drag for rotation."""
        if self.last_pos:
            dx = event.x() - self.last_pos.x()
            dy = event.y() - self.last_pos.y()
            
            self.angle_y += dx * 0.5
            self.angle_x += dy * 0.5
            
            self.last_pos = event.pos()
            self.update()
            
    def mouseReleaseEvent(self, event):
        """Handle mouse release."""
        self.last_pos = None
        
    def mouseDoubleClickEvent(self, event):
        """Toggle auto-rotate on double click."""
        self.auto_rotate = not self.auto_rotate


class Cube3DViewer(QWidget):
    """Widget container for the 3D cube viewer."""
    
    def __init__(self):
        super().__init__()
        self.initUI()
        
    def initUI(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        
        # Header with title and block type selector
        header_layout = QHBoxLayout()
        
        self.title_label = QLabel("Live 3D Projection 16x texture")
        self.title_label.setStyleSheet("font-weight: bold; font-size: 11px; color: #333;")
        header_layout.addWidget(self.title_label)
        
        header_layout.addStretch()
        
        # Block type selector
        self.block_selector = QComboBox()
        self.block_selector.addItem("Cube", OpenGLCubeWidget.BLOCK_CUBE)
        self.block_selector.addItem("Slab", OpenGLCubeWidget.BLOCK_SLAB)
        self.block_selector.addItem("Stairs", OpenGLCubeWidget.BLOCK_STAIRS)
        self.block_selector.setToolTip("Select block shape to preview")
        self.block_selector.setMinimumWidth(70)
        self.block_selector.currentIndexChanged.connect(self.on_block_type_changed)
        header_layout.addWidget(self.block_selector)
        
        layout.addLayout(header_layout)
        
        self.gl_widget = OpenGLCubeWidget()
        self.gl_widget.setMinimumSize(200, 200)
        self.gl_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.gl_widget)
        
        self.hint_label = QLabel("Drag to rotate • Double-click to toggle auto-rotate")
        self.hint_label.setAlignment(Qt.AlignCenter)
        self.hint_label.setStyleSheet("color: #666; font-size: 9px;")
        layout.addWidget(self.hint_label)
    
    def on_block_type_changed(self, index):
        """Handle block type selection change."""
        block_type = self.block_selector.itemData(index)
        self.gl_widget.set_block_type(block_type)
        
    def update_texture(self, pil_image):
        """Update the cube texture."""
        self.gl_widget.load_texture_from_pil(pil_image)