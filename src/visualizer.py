import sys
from app.window_app import WindowApp
from PyQt6.QtWidgets import QApplication

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = WindowApp()
    window.show()
    sys.exit(app.exec())