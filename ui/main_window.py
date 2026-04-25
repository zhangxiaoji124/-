import datetime
import os

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QPixmap
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from services.note_service import NoteManager
from services.ai_service import AIReasoner
from services.ocr_service import OCRProcessor
from services.text_service import TextProcessor
from ui.styles import get_modern_stylesheet
from ui.threads import MindMapThread, OCRThread, ProcessThread, RecognizeThread, RecordThread


class MainWindow(QMainWindow):
    """主窗口（现代化UI + 模块化业务）"""

    def __init__(self):
        super().__init__()
        self.note_manager = NoteManager()
        self.record_thread = None
        self.current_note = None
        self.init_ui()
        self.refresh_ocr_engine_status()
        self.refresh_ai_status()
        self.load_notes_list()

    def init_ui(self):
        self.setWindowTitle("智能语音笔记 + 自动思维导图生成器")
        self.setGeometry(80, 60, 1500, 940)
        self.setStyleSheet(get_modern_stylesheet())
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        splitter = QSplitter(Qt.Horizontal)
        left_panel = self.create_left_panel()
        left_panel.setObjectName("leftPanel")
        right_panel = self.create_right_panel()
        right_panel.setObjectName("rightPanel")
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        main_layout.addWidget(splitter)

    def create_left_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        title_label = QLabel("📝 我的笔记")
        title_label.setFont(QFont("Microsoft YaHei", 15, QFont.Bold))
        layout.addWidget(title_label)
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("🔍 搜索笔记...")
        self.search_input.returnPressed.connect(self.search_notes)
        layout.addWidget(self.search_input)
        self.notes_list = QListWidget()
        self.notes_list.itemClicked.connect(self.on_note_selected)
        layout.addWidget(self.notes_list)
        btn_layout = QHBoxLayout()
        new_btn = QPushButton("➕ 新建")
        new_btn.setObjectName("primaryBtn")
        new_btn.clicked.connect(self.create_new_note)
        delete_btn = QPushButton("🗑️ 删除")
        delete_btn.setObjectName("dangerBtn")
        delete_btn.clicked.connect(self.delete_selected_note)
        btn_layout.addWidget(new_btn)
        btn_layout.addWidget(delete_btn)
        layout.addLayout(btn_layout)
        return panel

    def create_right_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.tab_widget = QTabWidget()
        self.tab_widget.addTab(self.create_record_tab(), "🎤 语音录入")
        self.tab_widget.addTab(self.create_edit_tab(), "✏️ 编辑笔记")
        self.tab_widget.addTab(self.create_mindmap_tab(), "🧠 思维导图")
        layout.addWidget(self.tab_widget)
        return panel

    def create_record_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        title_group = QGroupBox("笔记标题")
        title_layout = QVBoxLayout()
        self.title_input = QLineEdit()
        self.title_input.setPlaceholderText("请输入笔记标题（可选，不填将自动生成）")
        title_layout.addWidget(self.title_input)
        title_group.setLayout(title_layout)
        layout.addWidget(title_group)

        record_group = QGroupBox("语音录制")
        record_layout = QVBoxLayout()
        self.record_status = QLabel('点击"开始录音"按钮开始录制')
        self.record_status.setAlignment(Qt.AlignCenter)
        record_layout.addWidget(self.record_status)
        self.record_progress = QProgressBar()
        self.record_progress.setVisible(False)
        record_layout.addWidget(self.record_progress)
        btn_layout = QHBoxLayout()
        self.start_record_btn = QPushButton("🎙️ 开始录音")
        self.start_record_btn.setObjectName("primaryBtn")
        self.start_record_btn.clicked.connect(self.start_recording)
        self.stop_record_btn = QPushButton("⏹️ 停止录音")
        self.stop_record_btn.setObjectName("dangerBtn")
        self.stop_record_btn.setEnabled(False)
        self.stop_record_btn.clicked.connect(self.stop_recording)
        btn_layout.addWidget(self.start_record_btn)
        btn_layout.addWidget(self.stop_record_btn)
        record_layout.addLayout(btn_layout)
        record_group.setLayout(record_layout)
        layout.addWidget(record_group)

        result_group = QGroupBox("识别结果")
        result_layout = QVBoxLayout()
        self.recognized_text = QTextEdit()
        self.recognized_text.setPlaceholderText("语音识别结果将显示在这里...")
        result_layout.addWidget(self.recognized_text)
        result_group.setLayout(result_layout)
        layout.addWidget(result_group)

        action_layout = QHBoxLayout()
        import_img_btn = QPushButton("🖼️ 图片识别文字")
        import_img_btn.clicked.connect(self.import_image_for_ocr)
        save_btn = QPushButton("💾 保存笔记")
        save_btn.setObjectName("successBtn")
        save_btn.clicked.connect(self.save_note)
        action_layout.addWidget(import_img_btn)
        action_layout.addWidget(save_btn)
        layout.addLayout(action_layout)

        ai_group = QGroupBox("AI模型设置")
        ai_layout = QHBoxLayout()
        self.model_selector = QComboBox()
        self.model_selector.addItems(["qwen-plus", "qwen-turbo", "gpt-4o-mini", "gpt-4.1-mini"])
        current_model = os.getenv("OPENAI_MODEL", "qwen-plus")
        index = self.model_selector.findText(current_model)
        if index >= 0:
            self.model_selector.setCurrentIndex(index)
        apply_model_btn = QPushButton("应用模型")
        apply_model_btn.setObjectName("primaryBtn")
        apply_model_btn.clicked.connect(self.apply_ai_settings)
        self.ai_status_label = QLabel("AI状态：检测中...")
        ai_layout.addWidget(QLabel("模型"))
        ai_layout.addWidget(self.model_selector)
        ai_layout.addWidget(apply_model_btn)
        ai_layout.addWidget(self.ai_status_label)
        ai_group.setLayout(ai_layout)
        layout.addWidget(ai_group)

        self.ocr_engine_label = QLabel("OCR引擎状态：检测中...")
        layout.addWidget(self.ocr_engine_label)
        progress_group = QGroupBox("任务进度")
        progress_layout = QVBoxLayout()
        self.task_progress = QProgressBar()
        self.task_progress_log = QTextEdit()
        self.task_progress_log.setReadOnly(True)
        self.task_progress_log.setMaximumHeight(120)
        progress_layout.addWidget(self.task_progress)
        progress_layout.addWidget(self.task_progress_log)
        progress_group.setLayout(progress_layout)
        layout.addWidget(progress_group)
        layout.addStretch()
        return tab

    def create_edit_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        info_layout = QFormLayout()
        self.edit_id_label = QLabel()
        self.edit_created_label = QLabel()
        self.edit_updated_label = QLabel()
        info_layout.addRow("ID:", self.edit_id_label)
        info_layout.addRow("创建时间:", self.edit_created_label)
        info_layout.addRow("更新时间:", self.edit_updated_label)
        layout.addLayout(info_layout)
        self.keywords_display = QTextEdit()
        self.keywords_display.setMaximumHeight(80)
        layout.addWidget(self.keywords_display)
        self.content_editor = QTextEdit()
        layout.addWidget(self.content_editor)
        btn_layout = QHBoxLayout()
        update_btn = QPushButton("💾 更新笔记")
        update_btn.setObjectName("primaryBtn")
        update_btn.clicked.connect(self.update_current_note)
        export_txt_btn = QPushButton("📄 导出TXT")
        export_txt_btn.clicked.connect(lambda: self.export_note("txt"))
        export_json_btn = QPushButton("📋 导出JSON")
        export_json_btn.clicked.connect(lambda: self.export_note("json"))
        btn_layout.addWidget(update_btn)
        btn_layout.addWidget(export_txt_btn)
        btn_layout.addWidget(export_json_btn)
        layout.addLayout(btn_layout)
        return tab

    def create_mindmap_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.mindmap_label = QLabel("思维导图将在这里显示")
        self.mindmap_label.setAlignment(Qt.AlignCenter)
        self.mindmap_label.setMinimumSize(800, 600)
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(self.mindmap_label)
        layout.addWidget(scroll_area)
        btn_layout = QHBoxLayout()
        regenerate_btn = QPushButton("🔄 重新生成")
        regenerate_btn.clicked.connect(self.regenerate_mindmap)
        open_folder_btn = QPushButton("📂 打开文件夹")
        open_folder_btn.clicked.connect(self.open_mindmap_folder)
        btn_layout.addWidget(regenerate_btn)
        btn_layout.addWidget(open_folder_btn)
        layout.addLayout(btn_layout)
        return tab

    def refresh_ocr_engine_status(self):
        engine = OCRProcessor.detect_available_engine()
        if engine == "不可用":
            self.ocr_engine_label.setText("OCR引擎状态：❌ 不可用")
        elif engine == "Tesseract":
            self.ocr_engine_label.setText("OCR引擎状态：✅ Tesseract（优先）")
        else:
            self.ocr_engine_label.setText("OCR引擎状态：✅ EasyOCR（回退）")

    def apply_ai_settings(self):
        model = self.model_selector.currentText().strip()
        if model:
            os.environ["OPENAI_MODEL"] = model
        self.refresh_ai_status()
        QMessageBox.information(self, "提示", f"已切换模型为：{model}")

    def refresh_ai_status(self):
        model = os.getenv("OPENAI_MODEL", "未设置")
        base_url = os.getenv("OPENAI_BASE_URL", "").strip()
        has_key = bool(os.getenv("OPENAI_API_KEY", "").strip())
        reasoner = AIReasoner()
        if reasoner.client is not None:
            provider = "百炼兼容模式" if "dashscope" in base_url else "OpenAI兼容模式"
            self.ai_status_label.setText(f"AI状态：✅ 运行中 | {provider} | {model}")
        elif has_key:
            self.ai_status_label.setText(f"AI状态：⚠️ Key已设置，连接未就绪 | {model}")
        else:
            self.ai_status_label.setText("AI状态：❌ 未配置API Key，将使用本地规则推理")

    def load_notes_list(self):
        self.notes_list.clear()
        notes = self.note_manager.get_all_notes()
        for note in sorted(notes, key=lambda x: x.created_at, reverse=True):
            item = QListWidgetItem()
            item.setText(f"{note.title}\n{note.created_at}")
            item.setData(Qt.UserRole, note.id)
            self.notes_list.addItem(item)

    def on_note_selected(self, item):
        note_id = item.data(Qt.UserRole)
        note = self.note_manager.get_note(note_id)
        if note:
            self.current_note = note
            self.display_note(note)

    def display_note(self, note):
        self.edit_id_label.setText(note.id)
        self.edit_created_label.setText(note.created_at)
        self.edit_updated_label.setText(note.updated_at)
        self.keywords_display.setText(", ".join(note.keywords))
        self.content_editor.setText(note.content)
        if note.mindmap_file and os.path.exists(note.mindmap_file):
            self.display_mindmap(note.mindmap_file)
        else:
            self.mindmap_label.setText("暂无思维导图")

    def display_mindmap(self, mindmap_file):
        try:
            pixmap = QPixmap(mindmap_file)
            if not pixmap.isNull():
                scaled = pixmap.scaled(self.mindmap_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.mindmap_label.setPixmap(scaled)
                self.mindmap_label.setText("")
            else:
                self.mindmap_label.setText("无法加载思维导图")
        except Exception as exc:
            self.mindmap_label.setText(f"加载失败: {exc}")

    def start_recording(self):
        self.start_record_btn.setEnabled(False)
        self.stop_record_btn.setEnabled(True)
        self.record_status.setText("🔴 正在录音...")
        self.record_progress.setVisible(True)
        self.record_progress.setValue(0)
        self.record_thread = RecordThread()
        self.record_thread.recording_stopped.connect(self.on_recording_stopped)
        self.record_thread.error_occurred.connect(self.on_record_error)
        self.record_thread.start()
        self.progress_timer = QTimer()
        self.progress_timer.timeout.connect(self.update_progress)
        self.progress_timer.start(100)

    def stop_recording(self):
        if self.record_thread:
            self.record_thread.stop()
            self.progress_timer.stop()

    def update_progress(self):
        current = self.record_progress.value()
        if current < 99:
            self.record_progress.setValue(current + 1)

    def on_recording_stopped(self, audio_file):
        self.start_record_btn.setEnabled(True)
        self.stop_record_btn.setEnabled(False)
        self.record_status.setText(f"✅ 录音已保存: {audio_file}")
        self.record_progress.setValue(100)
        self.recognize_audio(audio_file)

    def on_record_error(self, error_msg):
        self.start_record_btn.setEnabled(True)
        self.stop_record_btn.setEnabled(False)
        self.record_status.setText(f"❌ 录音失败: {error_msg}")
        QMessageBox.critical(self, "错误", f"录音失败: {error_msg}")

    def recognize_audio(self, audio_file):
        self.record_status.setText("🔄 正在识别语音...")
        self.recognize_thread = RecognizeThread(audio_file)
        self.recognize_thread.recognition_completed.connect(self.on_recognition_completed)
        self.recognize_thread.error_occurred.connect(self.on_recognize_error)
        self.recognize_thread.start()

    def on_recognition_completed(self, text):
        if text:
            self.recognized_text.setText(text)
            self.record_status.setText("✅ 识别完成")
            self.process_text(text)
        else:
            self.record_status.setText("❌ 识别失败，请重试")
            QMessageBox.warning(self, "警告", "语音识别失败，请检查网络连接或重试")

    def on_recognize_error(self, error_msg):
        self.record_status.setText(f"❌ 识别错误: {error_msg}")
        QMessageBox.critical(self, "错误", f"识别失败: {error_msg}")

    def update_task_progress(self, task_name: str, current: int, total: int):
        percent = int((current / max(total, 1)) * 100)
        self.task_progress.setValue(percent)
        now = datetime.datetime.now().strftime("%H:%M:%S")
        self.task_progress_log.append(f"[{now}] {task_name} ({current}/{total})")

    def import_image_for_ocr(self):
        image_file, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "图片文件 (*.png *.jpg *.jpeg *.bmp *.webp)")
        if not image_file:
            return
        self.update_task_progress("图片OCR识别开始", 1, 3)
        self.record_status.setText("🔄 正在识别图片文字...")
        self.ocr_thread = OCRThread(image_file)
        self.ocr_thread.ocr_completed.connect(self.on_ocr_completed)
        self.ocr_thread.error_occurred.connect(self.on_ocr_error)
        self.ocr_thread.start()

    def on_ocr_completed(self, text: str):
        if not text:
            self.update_task_progress("图片OCR识别完成（无文本）", 3, 3)
            QMessageBox.warning(self, "提示", "未从图片中识别到文字，请尝试更清晰图片")
            return
        self.recognized_text.setText(text)
        self.record_status.setText("✅ 图片文字识别完成")
        self.update_task_progress("图片OCR识别完成", 2, 3)
        self.process_text(text)

    def on_ocr_error(self, error_msg: str):
        self.update_task_progress("图片OCR识别失败", 3, 3)
        QMessageBox.critical(self, "错误", f"OCR识别失败: {error_msg}")

    def process_text(self, text):
        self.update_task_progress("文本关键词/摘要提取", 3, 3)
        self.process_thread = ProcessThread(text)
        self.process_thread.processing_completed.connect(self.on_processing_completed)
        self.process_thread.error_occurred.connect(self.on_process_error)
        self.process_thread.start()

    def on_processing_completed(self, keywords, summary):
        if keywords:
            self.record_status.setText(f"✅ 已提取关键词: {', '.join(keywords[:5])}")

    def on_process_error(self, error_msg):
        QMessageBox.critical(self, "错误", f"文本处理失败: {error_msg}")

    def save_note(self):
        content = self.recognized_text.toPlainText()
        if not content:
            QMessageBox.warning(self, "警告", "没有可保存的内容")
            return
        self.refresh_ai_status()
        self.task_progress.setValue(0)
        self.task_progress_log.clear()
        self.update_task_progress("准备保存笔记", 1, 5)
        title = self.title_input.text().strip()
        keywords = TextProcessor().extract_keywords(content, top_k=10)
        self.update_task_progress("关键词提取完成", 2, 5)
        if not title:
            title = keywords[0] if keywords else "未命名笔记"
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.update_task_progress("启动AI思考与导图线程", 3, 5)
        self.mindmap_thread = MindMapThread(title, keywords, content, timestamp)
        self.mindmap_thread.progress_changed.connect(self.on_mindmap_progress)
        self.mindmap_thread.mindmap_generated.connect(lambda mf: self.on_mindmap_generated(mf, title, content, keywords))
        self.mindmap_thread.error_occurred.connect(self.on_mindmap_error)
        self.mindmap_thread.start()

    def on_mindmap_progress(self, task_name: str, current: int, total: int):
        self.update_task_progress(task_name, 3 + current, 6)

    def on_mindmap_generated(self, mindmap_file, title, content, keywords):
        self.update_task_progress("写入笔记数据库", 5, 5)
        note = self.note_manager.create_note(title=title, content=content, keywords=keywords, mindmap_file=mindmap_file)
        self.current_note = note
        self.load_notes_list()
        self.title_input.clear()
        self.recognized_text.clear()
        self.record_status.setText('点击"开始录音"按钮开始录制')
        self.record_progress.setVisible(False)
        self.task_progress.setValue(100)
        self.tab_widget.setCurrentIndex(1)
        self.display_note(note)

    def on_mindmap_error(self, error_msg):
        self.update_task_progress("导图生成失败", 5, 5)
        QMessageBox.critical(self, "错误", f"思维导图生成失败: {error_msg}")

    def create_new_note(self):
        self.title_input.clear()
        self.recognized_text.clear()
        self.content_editor.clear()
        self.keywords_display.clear()
        self.current_note = None
        self.tab_widget.setCurrentIndex(0)

    def delete_selected_note(self):
        current_item = self.notes_list.currentItem()
        if not current_item:
            QMessageBox.warning(self, "警告", "请先选择要删除的笔记")
            return
        note_id = current_item.data(Qt.UserRole)
        note = self.note_manager.get_note(note_id)
        if not note:
            return
        if QMessageBox.question(self, "确认删除", f'确定要删除笔记 "{note.title}" 吗？', QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
            if self.note_manager.delete_note(note_id):
                self.load_notes_list()
                self.content_editor.clear()
                self.keywords_display.clear()

    def update_current_note(self):
        if not self.current_note:
            QMessageBox.warning(self, "警告", "请先选择要更新的笔记")
            return
        content = self.content_editor.toPlainText()
        title = self.title_input.text().strip() or self.current_note.title
        keywords = TextProcessor().extract_keywords(content, top_k=10)
        self.note_manager.update_note(self.current_note.id, title=title, content=content, keywords=keywords)
        self.current_note = self.note_manager.get_note(self.current_note.id)
        self.load_notes_list()
        self.display_note(self.current_note)

    def export_note(self, format):
        if not self.current_note:
            QMessageBox.warning(self, "警告", "请先选择要导出的笔记")
            return
        filepath = self.note_manager.export_note(self.current_note.id, format)
        if filepath:
            QMessageBox.information(self, "成功", f"笔记已导出到:\n{filepath}")

    def search_notes(self):
        query = self.search_input.text().strip()
        if not query:
            self.load_notes_list()
            return
        self.notes_list.clear()
        for note in sorted(self.note_manager.search_notes(query), key=lambda x: x.created_at, reverse=True):
            item = QListWidgetItem()
            item.setText(f"{note.title}\n{note.created_at}")
            item.setData(Qt.UserRole, note.id)
            self.notes_list.addItem(item)

    def regenerate_mindmap(self):
        if not self.current_note:
            QMessageBox.warning(self, "警告", "请先选择笔记")
            return
        content = self.content_editor.toPlainText()
        title = self.current_note.title
        keywords = self.current_note.keywords
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.task_progress_log.clear()
        self.task_progress.setValue(0)
        self.update_task_progress("开始重新生成导图", 1, 4)
        self.mindmap_thread = MindMapThread(title, keywords, content, timestamp)
        self.mindmap_thread.progress_changed.connect(self.on_regenerate_progress)
        self.mindmap_thread.mindmap_generated.connect(self.on_mindmap_regenerated)
        self.mindmap_thread.error_occurred.connect(self.on_mindmap_error)
        self.mindmap_thread.start()

    def on_regenerate_progress(self, task_name: str, current: int, total: int):
        self.update_task_progress(task_name, 1 + current, 4)

    def on_mindmap_regenerated(self, mindmap_file):
        self.note_manager.update_note(self.current_note.id, mindmap_file=mindmap_file)
        self.current_note = self.note_manager.get_note(self.current_note.id)
        self.display_mindmap(mindmap_file)
        self.update_task_progress("重新生成完成", 4, 4)

    def open_mindmap_folder(self):
        folder = "mindmaps"
        if os.path.exists(folder):
            os.startfile(folder)
        else:
            QMessageBox.warning(self, "警告", "思维导图文件夹不存在")

    def closeEvent(self, event):
        if self.record_thread and self.record_thread.isRunning():
            self.record_thread.stop()
        event.accept()
