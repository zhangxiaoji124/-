import datetime

from PyQt5.QtCore import QThread, pyqtSignal

from services.ai_service import AIReasoner
from services.mindmap_service import MindMapGenerator
from services.ocr_service import OCRProcessor
from services.text_service import TextProcessor
from services.voice_service import SpeechRecognizer, VoiceRecorder


class RecordThread(QThread):
    recording_started = pyqtSignal()
    recording_stopped = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.recorder = VoiceRecorder()
        self.should_stop = False

    def run(self):
        try:
            self.recorder.start_recording()
            self.recording_started.emit()
            while not self.should_stop:
                self.msleep(100)
            self.recorder.stop_recording()
            audio_file = f"audio_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
            self.recorder.save_audio(audio_file)
            self.recording_stopped.emit(audio_file)
        except Exception as exc:
            self.error_occurred.emit(str(exc))

    def stop(self):
        self.should_stop = True


class RecognizeThread(QThread):
    recognition_completed = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(self, audio_file):
        super().__init__()
        self.audio_file = audio_file
        self.recognizer = SpeechRecognizer()

    def run(self):
        try:
            self.recognition_completed.emit(self.recognizer.recognize_audio_file(self.audio_file))
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class OCRThread(QThread):
    ocr_completed = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(self, image_file):
        super().__init__()
        self.image_file = image_file
        self.ocr = OCRProcessor()

    def run(self):
        try:
            self.ocr_completed.emit(self.ocr.recognize_image_text(self.image_file))
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class ProcessThread(QThread):
    processing_completed = pyqtSignal(list, str)
    error_occurred = pyqtSignal(str)

    def __init__(self, text):
        super().__init__()
        self.text = text
        self.processor = TextProcessor()

    def run(self):
        try:
            keywords = self.processor.extract_keywords(self.text, top_k=10)
            summary = self.processor.summarize_text(self.text, sentence_count=3)
            self.processing_completed.emit(keywords, summary)
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class MindMapThread(QThread):
    mindmap_generated = pyqtSignal(str)
    progress_changed = pyqtSignal(str, int, int)
    error_occurred = pyqtSignal(str)

    def __init__(self, title, keywords, content, timestamp):
        super().__init__()
        self.title = title
        self.keywords = keywords
        self.content = content
        self.timestamp = timestamp
        self.generator = MindMapGenerator()
        self.reasoner = AIReasoner()

    def run(self):
        try:
            self.progress_changed.emit("AI思考整理", 1, 3)
            outline = self.reasoner.build_outline(self.title, self.content, self.keywords)
            self.progress_changed.emit("导图结构构建", 2, 3)
            mindmap_file = self.generator.generate_mindmap(
                title=self.title,
                keywords=self.keywords,
                content=self.content,
                output_filename=f"mindmap_{self.timestamp}.png",
                outline=outline,
            )
            self.progress_changed.emit("导图渲染完成", 3, 3)
            self.mindmap_generated.emit(mindmap_file)
        except Exception as exc:
            self.error_occurred.emit(str(exc))
