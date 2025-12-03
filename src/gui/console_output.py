from PyQt5.QtWidgets import QWidget, QVBoxLayout, QTextEdit, QLabel
from PyQt5.QtCore import Qt, pyqtSignal, QObject
from PyQt5.QtGui import QTextCursor, QColor
import sys


class ConsoleStream(QObject):
    """Custom stream to redirect stdout/stderr to console widget."""
    text_written = pyqtSignal(str)
    
    def write(self, text):
        self.text_written.emit(str(text))
        
    def flush(self):
        pass


class ConsoleOutput(QWidget):
    """Separate console window showing generation progress."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.initUI()
        
    def initUI(self):
        self.setWindowTitle('Generation Console')
        self.setGeometry(100, 100, 500, 300)
        self.setWindowFlags(Qt.Window)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        
        self.title_label = QLabel("Generation Progress")
        self.title_label.setStyleSheet("font-weight: bold; font-size: 12px;")
        layout.addWidget(self.title_label)
        
        self.console_text = QTextEdit()
        self.console_text.setReadOnly(True)
        self.console_text.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #d4d4d4;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 11px;
                border: 1px solid #555;
            }
        """)
        layout.addWidget(self.console_text)
        
        # Stream for capturing output
        self.stream = ConsoleStream()
        self.stream.text_written.connect(self.append_text)

    def append_message(self, message, color=None):
        """Append a message to the console with optional color."""
        cursor = self.console_text.textCursor()
        cursor.movePosition(QTextCursor.End)
        
        if color:
            html = f'<span style="color: {color};">{message}</span><br>'
            cursor.insertHtml(html)
        else:
            cursor.insertText(message + '\n')
            
        self.console_text.setTextCursor(cursor)
        self.console_text.ensureCursorVisible()
        
    def append_text(self, text):
        """Append raw text to console."""
        if text.strip():
            cursor = self.console_text.textCursor()
            cursor.movePosition(QTextCursor.End)
            cursor.insertText(text)
            self.console_text.setTextCursor(cursor)
            self.console_text.ensureCursorVisible()
    
    def log_info(self, message):
        """Log an info message."""
        self.append_message(f"[INFO] {message}", "#4fc3f7")
        
    def log_success(self, message):
        """Log a success message."""
        self.append_message(f"[SUCCESS] {message}", "#81c784")
        
    def log_warning(self, message):
        """Log a warning message."""
        self.append_message(f"[WARNING] {message}", "#ffb74d")
        
    def log_error(self, message):
        """Log an error message."""
        self.append_message(f"[ERROR] {message}", "#e57373")
        
    def log_progress(self, step, total, message=""):
        """Log progress update."""
        percentage = int((step / total) * 100)
        bar_length = 30
        filled = int(bar_length * step / total)
        bar = '█' * filled + '░' * (bar_length - filled)
        self.append_message(f"[{bar}] {percentage}% - Step {step}/{total} {message}", "#ce93d8")
        
    def clear(self):
        """Clear the console."""
        self.console_text.clear()
        
    def display_message(self, message):
        """Legacy method for compatibility."""
        self.append_message(message)