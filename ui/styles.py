def get_modern_stylesheet() -> str:
    """Vue3 风格灵感的现代化样式"""
    return """
        QMainWindow {
            background: #f5f7fb;
        }
        QWidget#leftPanel, QWidget#rightPanel {
            background: #ffffff;
            border-radius: 14px;
        }
        QTabWidget::pane {
            border: 1px solid #e8ebf2;
            border-radius: 12px;
            background: white;
        }
        QTabBar::tab {
            background: #eef2ff;
            color: #334155;
            padding: 10px 18px;
            border-radius: 8px;
            margin-right: 6px;
        }
        QTabBar::tab:selected {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6366f1, stop:1 #8b5cf6);
            color: white;
        }
        QGroupBox {
            border: 1px solid #e9edf5;
            border-radius: 10px;
            margin-top: 10px;
            padding-top: 10px;
            font-weight: 600;
            background: #ffffff;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 12px;
            color: #334155;
        }
        QPushButton {
            border: none;
            border-radius: 8px;
            padding: 10px 16px;
            font-weight: 600;
            background: #94a3b8;
            color: white;
        }
        QPushButton#primaryBtn {
            background: #6366f1;
        }
        QPushButton#successBtn {
            background: #10b981;
        }
        QPushButton#dangerBtn {
            background: #ef4444;
        }
        QLineEdit, QTextEdit, QListWidget {
            border: 1px solid #d9e1ef;
            border-radius: 8px;
            background: white;
            padding: 8px;
        }
        QLineEdit:focus, QTextEdit:focus {
            border: 1px solid #6366f1;
        }
        QListWidget::item:selected {
            background: #e0e7ff;
            color: #1e293b;
        }
        QProgressBar {
            border: 1px solid #e2e8f0;
            border-radius: 7px;
            text-align: center;
            background: #f8fafc;
        }
        QProgressBar::chunk {
            border-radius: 7px;
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #6366f1, stop:1 #22c55e);
        }
    """
