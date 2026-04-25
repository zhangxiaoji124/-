import os
import json
import datetime
import wave
import threading
import sys
import math
import re
import textwrap
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict
import pyaudio
import speech_recognition as sr
import jieba
import jieba.analyse
from collections import Counter
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QTextEdit,
                             QListWidget, QListWidgetItem, QFileDialog,
                             QMessageBox, QSplitter, QGroupBox, QLineEdit,
                             QProgressBar, QTabWidget, QFrame, QScrollArea,
                             QDialog, QDialogButtonBox, QFormLayout, QComboBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QIcon, QPixmap, QTextCursor

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    import easyocr
except Exception:
    easyocr = None


@dataclass
class Note:
    """笔记数据类"""
    id: str
    title: str
    content: str
    keywords: List[str]
    created_at: str
    updated_at: str
    audio_file: Optional[str] = None
    mindmap_file: Optional[str] = None


class VoiceRecorder:
    """语音录制器"""

    def __init__(self, sample_rate=16000, channels=1, chunk_size=1024):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.audio = pyaudio.PyAudio()
        self.is_recording = False
        self.frames = []
        self.stream = None

    def start_recording(self):
        """开始录音"""
        self.is_recording = True
        self.frames = []

        self.stream = self.audio.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )

        def record():
            while self.is_recording:
                try:
                    data = self.stream.read(self.chunk_size)
                    self.frames.append(data)
                except Exception as e:
                    print(f"录音错误: {e}")
                    break

        self.record_thread = threading.Thread(target=record)
        self.record_thread.start()

    def stop_recording(self):
        """停止录音"""
        self.is_recording = False
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        if hasattr(self, 'record_thread'):
            self.record_thread.join()

    def save_audio(self, filename: str) -> str:
        """保存音频文件"""
        if not filename.endswith('.wav'):
            filename += '.wav'

        wf = wave.open(filename, 'wb')
        wf.setnchannels(self.channels)
        wf.setsampwidth(self.audio.get_sample_size(pyaudio.paInt16))
        wf.setframerate(self.sample_rate)
        wf.writeframes(b''.join(self.frames))
        wf.close()

        return filename

    def cleanup(self):
        """清理资源"""
        self.audio.terminate()


class SpeechRecognizer:
    """语音识别器"""

    def __init__(self, language='zh-CN'):
        self.recognizer = sr.Recognizer()
        self.language = language

    def recognize_audio_file(self, audio_file: str) -> str:
        """从音频文件识别语音"""
        try:
            with sr.AudioFile(audio_file) as source:
                audio_data = self.recognizer.record(source)

            text = self.recognizer.recognize_google(audio_data, language=self.language)
            return text

        except sr.UnknownValueError:
            return ""
        except sr.RequestError as e:
            return ""


class OCRProcessor:
    """图像文字识别器"""
    _easyocr_reader = None

    @staticmethod
    def detect_available_engine() -> str:
        """检测当前可用OCR引擎"""
        if pytesseract is not None:
            try:
                if hasattr(pytesseract, "get_tesseract_version"):
                    _ = pytesseract.get_tesseract_version()
                    return "Tesseract"
            except Exception:
                pass

        global easyocr
        if easyocr is None:
            try:
                import easyocr as _easyocr
                easyocr = _easyocr
            except Exception:
                easyocr = None
        if easyocr is not None:
            return "EasyOCR"
        return "不可用"

    def recognize_image_text(self, image_path: str) -> str:
        """识别图片中的文字"""
        if Image is None:
            raise RuntimeError("OCR依赖未安装，请先安装 pillow")

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片不存在: {image_path}")

        # 先尝试 Tesseract（更轻量），失败则自动回退 EasyOCR
        if pytesseract is not None:
            try:
                if hasattr(pytesseract, "pytesseract") and not getattr(pytesseract.pytesseract, "tesseract_cmd", ""):
                    possible_paths = [
                        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                    ]
                    for exe_path in possible_paths:
                        if os.path.exists(exe_path):
                            pytesseract.pytesseract.tesseract_cmd = exe_path
                            break

                image = Image.open(image_path)
                text = pytesseract.image_to_string(image, lang='chi_sim+eng').strip()
                if text:
                    return text
            except Exception:
                pass

        global easyocr
        if easyocr is None:
            try:
                import easyocr as _easyocr
                easyocr = _easyocr
            except Exception:
                easyocr = None

        if easyocr is None:
            raise RuntimeError("未检测到可用OCR引擎。请安装Tesseract或安装easyocr")

        if OCRProcessor._easyocr_reader is None:
            OCRProcessor._easyocr_reader = easyocr.Reader(['ch_sim', 'en'], gpu=False)
        result = OCRProcessor._easyocr_reader.readtext(image_path, detail=0, paragraph=True)
        return "\n".join([line.strip() for line in result if line.strip()])


class AIReasoner:
    """AI自动思考引擎：将文本整理为分层导图结构"""

    def __init__(self):
        self.client = None
        self._init_client()

    def _init_client(self):
        if OpenAI is None:
            return
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return
        base_url = os.getenv("OPENAI_BASE_URL", "").strip()
        try:
            if base_url:
                self.client = OpenAI(api_key=api_key, base_url=base_url)
            else:
                self.client = OpenAI(api_key=api_key)
        except Exception:
            self.client = None

    def build_outline(self, title: str, content: str, keywords: List[str]) -> Dict[str, Any]:
        """生成导图大纲，优先使用AI，失败后回退到规则生成"""
        if self.client:
            ai_outline = self._build_outline_by_ai(title, content, keywords)
            if ai_outline:
                return ai_outline
        return self._build_outline_by_rules(title, content, keywords)

    def _build_outline_by_ai(self, title: str, content: str, keywords: List[str]) -> Optional[Dict[str, Any]]:
        prompt = f"""
你是中文知识整理专家。请将给定内容整理为“中心主题-一级主题-二级要点”的层次导图结构。
输出必须是 JSON，格式如下：
{{
  "summary": "一句话总览",
  "sections": [
    {{
      "topic": "一级主题",
      "points": ["二级要点1", "二级要点2", "二级要点3"]
    }}
  ]
}}
要求：
1) 一级主题 4-6 个；
2) 每个一级主题 2-4 个要点；
3) 表达简洁、逻辑清晰、适合思维导图展示；
4) 只能输出 JSON，不要解释文字。

标题：{title}
关键词：{", ".join(keywords)}
内容：{content[:2600]}
"""
        try:
            response = self.client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4
            )
            raw = response.choices[0].message.content.strip()
            cleaned = raw.strip("`")
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()
            data = json.loads(cleaned)
            if self._is_valid_outline(data):
                return data
        except Exception:
            return None
        return None

    def _build_outline_by_rules(self, title: str, content: str, keywords: List[str]) -> Dict[str, Any]:
        sentences = re.split(r'[。！？!?；;\n]+', content)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            sentences = ["暂无可分析内容"]

        sections = []
        for keyword in keywords[:6]:
            points = [s[:38] + ("..." if len(s) > 38 else "") for s in sentences if keyword in s][:3]
            if not points:
                points = sentences[:2]
            sections.append({"topic": keyword, "points": points})

        if not sections:
            sections = [{"topic": "核心内容", "points": sentences[:3]}]

        summary = "；".join(sentences[:2])
        return {"summary": summary[:120], "sections": sections}

    @staticmethod
    def _is_valid_outline(data: Dict[str, Any]) -> bool:
        return (
            isinstance(data, dict)
            and isinstance(data.get("summary"), str)
            and isinstance(data.get("sections"), list)
            and len(data["sections"]) > 0
        )


class TextProcessor:
    """文本处理器"""

    def __init__(self, stop_words_file=None):
        if stop_words_file and os.path.exists(stop_words_file):
            jieba.analyse.set_stop_words(stop_words_file)

    def extract_keywords(self, text: str, top_k: int = 10) -> List[str]:
        """提取关键词"""
        keywords_tfidf = jieba.analyse.extract_tags(text, topK=top_k, withWeight=False)
        keywords_textrank = jieba.analyse.textrank(text, topK=top_k, withWeight=False)
        all_keywords = list(set(keywords_tfidf + keywords_textrank))
        return all_keywords[:top_k]

    def segment_text(self, text: str) -> List[str]:
        """分词"""
        words = jieba.lcut(text)
        filtered_words = [w for w in words if len(w.strip()) > 1 and w.strip().isalnum()]
        return filtered_words

    def get_word_frequency(self, text: str, top_n: int = 20) -> Dict[str, int]:
        """获取词频统计"""
        words = self.segment_text(text)
        word_freq = Counter(words)
        return dict(word_freq.most_common(top_n))

    def summarize_text(self, text: str, sentence_count: int = 3) -> str:
        """基于词频和句子得分的轻量摘要"""
        if not text.strip():
            return ""

        sentences = re.split(r'(?<=[。！？!?])', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if len(sentences) <= sentence_count:
            return "".join(sentences)

        word_freq = self.get_word_frequency(text, top_n=50)
        if not word_freq:
            return "".join(sentences[:sentence_count])

        sentence_scores = []
        for sentence in sentences:
            words = jieba.lcut(sentence)
            score = sum(word_freq.get(w, 0) for w in words)
            sentence_scores.append((sentence, score))

        top_sentences = sorted(sentence_scores, key=lambda x: x[1], reverse=True)[:sentence_count]
        selected = {s[0] for s in top_sentences}
        ordered = [s for s in sentences if s in selected]
        return "".join(ordered)


class MindMapGenerator:
    """思维导图生成器"""

    def __init__(self, output_dir='mindmaps'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._setup_chinese_font()

    def _setup_chinese_font(self):
        """设置中文字体"""
        try:
            font_path = 'C:/Windows/Fonts/simhei.ttf'
            if os.path.exists(font_path):
                font_prop = font_manager.FontProperties(fname=font_path)
                plt.rcParams['font.sans-serif'] = [font_prop.get_name()]
            else:
                plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
            plt.rcParams['axes.unicode_minus'] = False
        except Exception as e:
            print(f"字体设置警告: {e}")

    def generate_mindmap(self, title: str, keywords: List[str],
                        content: str, output_filename: str, outline: Optional[Dict[str, Any]] = None) -> str:
        """生成思维导图，支持AI分层大纲"""
        if not output_filename.endswith('.png'):
            output_filename += '.png'

        output_path = os.path.join(self.output_dir, output_filename)

        G = nx.Graph()
        summary_text = ""

        if outline and isinstance(outline, dict) and outline.get("sections"):
            summary_text = outline.get("summary", "")
            G.add_node(title, level=0, label=title)
            for idx, section in enumerate(outline.get("sections", [])[:8]):
                topic = section.get("topic", f"主题{idx + 1}")
                topic_node = f"topic_{idx}_{topic}"
                G.add_node(topic_node, level=1, label=topic)
                G.add_edge(title, topic_node)

                points = section.get("points", [])[:4]
                for point_index, point in enumerate(points):
                    point_node = f"point_{idx}_{point_index}"
                    G.add_node(point_node, level=2, label=self._truncate_text(point, 42))
                    G.add_edge(topic_node, point_node)
        else:
            G.add_node(title, level=0, label=title)
            for i, keyword in enumerate(keywords[:8]):
                G.add_node(keyword, level=1, label=keyword)
                G.add_edge(title, keyword)

                related_sentences = self._extract_related_sentences(content, keyword, max_sentences=3)
                for j, sentence in enumerate(related_sentences):
                    sub_node = f"{keyword}_{j+1}"
                    G.add_node(sub_node, level=2, label=self._truncate_text(sentence, 42))
                    G.add_edge(keyword, sub_node)

        self._draw_mindmap(G, title, output_path, summary_text=summary_text)

        return output_path

    def _extract_related_sentences(self, content: str, keyword: str, max_sentences: int = 3) -> List[str]:
        """提取与关键词相关的句子"""
        sentences = content.split('。')
        sentences = [s.strip() + '。' for s in sentences if s.strip() and keyword in s]
        return sentences[:max_sentences]

    def _draw_mindmap(self, G, title: str, output_path: str, summary_text: str = ""):
        """绘制思维导图（同心分层布局）"""
        fig, ax = plt.subplots(figsize=(18, 12))
        fig.patch.set_facecolor('#f9fbff')
        pos = self._build_layered_layout(G)

        node_colors = []
        node_sizes = []
        labels = {}

        for node in G.nodes():
            level = G.nodes[node].get('level', 0)
            if level == 0:
                node_colors.append('#4A6FA5')
                node_sizes.append(5200)
                labels[node] = self._wrap_text(G.nodes[node].get('label', node), 10)
            elif level == 1:
                node_colors.append('#5AA9E6')
                node_sizes.append(3000)
                labels[node] = self._wrap_text(G.nodes[node].get('label', node), 10)
            else:
                node_colors.append('#7FC8A9')
                node_sizes.append(1700)
                labels[node] = self._wrap_text(G.nodes[node].get('label', node), 14)

        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.95,
                               linewidths=1.5, edgecolors='white')
        nx.draw_networkx_edges(G, pos, width=1.8, alpha=0.65, edge_color='#8d99ae')
        nx.draw_networkx_labels(G, pos, labels, font_size=9, font_family='sans-serif', font_weight='bold')

        plt.title(f'思维导图 - {title}', fontsize=18, fontweight='bold', color='#1f2d3d', pad=20)
        if summary_text:
            plt.figtext(
                0.5, 0.02,
                f"内容摘要：{self._truncate_text(summary_text, 120)}",
                ha='center',
                fontsize=11,
                color='#334e68',
                bbox={"boxstyle": "round,pad=0.4", "facecolor": "#e8f1fa", "edgecolor": "#c3dafe"}
            )
        plt.axis('off')
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

    def _build_layered_layout(self, G):
        pos = {}
        center_nodes = [n for n, d in G.nodes(data=True) if d.get("level") == 0]
        level1_nodes = [n for n, d in G.nodes(data=True) if d.get("level") == 1]
        level2_nodes = [n for n, d in G.nodes(data=True) if d.get("level") == 2]

        if center_nodes:
            pos[center_nodes[0]] = np.array([0.0, 0.0])

        self._place_nodes_on_circle(level1_nodes, radius=3.8, pos=pos)

        for parent in level1_nodes:
            children = [c for c in G.neighbors(parent) if G.nodes[c].get("level") == 2]
            if not children:
                continue
            parent_xy = pos.get(parent, np.array([0.0, 0.0]))
            angle = math.atan2(parent_xy[1], parent_xy[0])
            self._place_nodes_on_arc(children, radius=2.1, center=parent_xy, base_angle=angle, pos=pos)

        for node in level2_nodes:
            if node not in pos:
                pos[node] = np.random.uniform(-5, 5, size=2)
        return pos

    @staticmethod
    def _place_nodes_on_circle(nodes, radius, pos):
        if not nodes:
            return
        step = 2 * math.pi / len(nodes)
        for i, node in enumerate(nodes):
            angle = i * step
            pos[node] = np.array([radius * math.cos(angle), radius * math.sin(angle)])

    @staticmethod
    def _place_nodes_on_arc(nodes, radius, center, base_angle, pos):
        if not nodes:
            return
        total_span = math.pi / 2
        if len(nodes) == 1:
            angles = [base_angle]
        else:
            start = base_angle - total_span / 2
            delta = total_span / (len(nodes) - 1)
            angles = [start + i * delta for i in range(len(nodes))]
        for node, angle in zip(nodes, angles):
            pos[node] = center + np.array([radius * math.cos(angle), radius * math.sin(angle)])

    @staticmethod
    def _truncate_text(text: str, limit: int) -> str:
        return text if len(text) <= limit else text[:limit - 3] + "..."

    @staticmethod
    def _wrap_text(text: str, width: int) -> str:
        return "\n".join(textwrap.wrap(text, width=width)) if text else ""


class NoteManager:
    """笔记管理器"""

    def __init__(self, storage_dir='notes'):
        self.storage_dir = storage_dir
        self.notes_file = os.path.join(storage_dir, 'notes_db.json')
        os.makedirs(storage_dir, exist_ok=True)
        self.notes: Dict[str, Note] = {}
        self._load_notes()

    def _load_notes(self):
        """加载笔记数据库"""
        if os.path.exists(self.notes_file):
            try:
                with open(self.notes_file, 'r', encoding='utf-8') as f:
                    notes_data = json.load(f)
                    for note_id, note_dict in notes_data.items():
                        self.notes[note_id] = Note(**note_dict)
            except Exception as e:
                print(f"加载笔记失败: {e}")

    def _save_notes(self):
        """保存笔记数据库"""
        try:
            notes_data = {nid: asdict(note) for nid, note in self.notes.items()}
            with open(self.notes_file, 'w', encoding='utf-8') as f:
                json.dump(notes_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存笔记失败: {e}")

    def create_note(self, title: str, content: str, keywords: List[str],
                   audio_file: Optional[str] = None,
                   mindmap_file: Optional[str] = None) -> Note:
        """创建新笔记"""
        note_id = datetime.datetime.now().strftime('%Y%m%d%H%M%S')
        now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        note = Note(
            id=note_id,
            title=title,
            content=content,
            keywords=keywords,
            created_at=now,
            updated_at=now,
            audio_file=audio_file,
            mindmap_file=mindmap_file
        )

        self.notes[note_id] = note
        self._save_notes()

        return note

    def get_note(self, note_id: str) -> Optional[Note]:
        """获取笔记"""
        return self.notes.get(note_id)

    def get_all_notes(self) -> List[Note]:
        """获取所有笔记"""
        return list(self.notes.values())

    def search_notes(self, query: str) -> List[Note]:
        """搜索笔记"""
        results = []
        for note in self.notes.values():
            if (query.lower() in note.title.lower() or
                query.lower() in note.content.lower() or
                any(query.lower() in kw.lower() for kw in note.keywords)):
                results.append(note)
        return results

    def update_note(self, note_id: str, **kwargs) -> Optional[Note]:
        """更新笔记"""
        note = self.notes.get(note_id)
        if not note:
            return None

        for key, value in kwargs.items():
            if hasattr(note, key):
                setattr(note, key, value)

        note.updated_at = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self._save_notes()

        return note

    def delete_note(self, note_id: str) -> bool:
        """删除笔记"""
        if note_id in self.notes:
            note = self.notes[note_id]
            if note.audio_file and os.path.exists(note.audio_file):
                os.remove(note.audio_file)
            if note.mindmap_file and os.path.exists(note.mindmap_file):
                os.remove(note.mindmap_file)

            del self.notes[note_id]
            self._save_notes()
            return True
        return False

    def export_note(self, note_id: str, format='txt') -> Optional[str]:
        """导出笔记"""
        note = self.notes.get(note_id)
        if not note:
            return None

        if format == 'txt':
            filename = f"{note.title}_{note.id}.txt"
            filepath = os.path.join(self.storage_dir, filename)

            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(f"标题: {note.title}\n")
                f.write(f"创建时间: {note.created_at}\n")
                f.write(f"更新时间: {note.updated_at}\n")
                f.write(f"关键词: {', '.join(note.keywords)}\n")
                f.write("="*50 + "\n\n")
                f.write(note.content)

            return filepath

        elif format == 'json':
            filename = f"{note.title}_{note.id}.json"
            filepath = os.path.join(self.storage_dir, filename)

            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(asdict(note), f, ensure_ascii=False, indent=2)

            return filepath

        return None


class RecordThread(QThread):
    """录音线程"""
    recording_started = pyqtSignal()
    recording_stopped = pyqtSignal(str)  # audio file path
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

            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            audio_file = f"audio_{timestamp}.wav"
            self.recorder.save_audio(audio_file)

            self.recording_stopped.emit(audio_file)
        except Exception as e:
            self.error_occurred.emit(str(e))

    def stop(self):
        self.should_stop = True


class RecognizeThread(QThread):
    """语音识别线程"""
    recognition_completed = pyqtSignal(str)  # recognized text
    error_occurred = pyqtSignal(str)

    def __init__(self, audio_file):
        super().__init__()
        self.audio_file = audio_file
        self.recognizer = SpeechRecognizer()

    def run(self):
        try:
            text = self.recognizer.recognize_audio_file(self.audio_file)
            self.recognition_completed.emit(text)
        except Exception as e:
            self.error_occurred.emit(str(e))


class OCRThread(QThread):
    """OCR识别线程"""
    ocr_completed = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(self, image_file):
        super().__init__()
        self.image_file = image_file
        self.ocr = OCRProcessor()

    def run(self):
        try:
            text = self.ocr.recognize_image_text(self.image_file)
            self.ocr_completed.emit(text)
        except Exception as e:
            self.error_occurred.emit(str(e))


class ProcessThread(QThread):
    """文本处理线程"""
    processing_completed = pyqtSignal(list, str)  # keywords, summary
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
        except Exception as e:
            self.error_occurred.emit(str(e))


class MindMapThread(QThread):
    """思维导图生成线程"""
    mindmap_generated = pyqtSignal(str)  # mindmap file path
    progress_changed = pyqtSignal(str, int, int)  # task_name, current, total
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
                outline=outline
            )
            self.progress_changed.emit("导图渲染完成", 3, 3)
            self.mindmap_generated.emit(mindmap_file)
        except Exception as e:
            self.error_occurred.emit(str(e))


class MainWindow(QMainWindow):
    """主窗口"""

    def __init__(self):
        super().__init__()
        self.note_manager = NoteManager()
        self.record_thread = None
        self.current_note = None

        self.init_ui()
        self.refresh_ocr_engine_status()
        self.load_notes_list()

    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle('智能语音笔记 + 自动思维导图生成器')
        self.setGeometry(100, 100, 1400, 900)
        self.setStyleSheet(self.get_stylesheet())

        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        # 创建分割器
        splitter = QSplitter(Qt.Horizontal)

        # 左侧面板 - 笔记列表
        left_panel = self.create_left_panel()
        splitter.addWidget(left_panel)

        # 右侧面板 - 内容区域
        right_panel = self.create_right_panel()
        splitter.addWidget(right_panel)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)

        main_layout.addWidget(splitter)

    def create_left_panel(self):
        """创建左侧面板"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(10)

        # 标题
        title_label = QLabel('📝 我的笔记')
        title_label.setFont(QFont('Microsoft YaHei', 14, QFont.Bold))
        title_label.setStyleSheet('color: #2c3e50; padding: 10px;')
        layout.addWidget(title_label)

        # 搜索框
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText('🔍 搜索笔记...')
        self.search_input.setStyleSheet('''
            QLineEdit {
                padding: 8px;
                border: 2px solid #ddd;
                border-radius: 5px;
                font-size: 12px;
            }
            QLineEdit:focus {
                border: 2px solid #3498db;
            }
        ''')
        self.search_input.returnPressed.connect(self.search_notes)
        layout.addWidget(self.search_input)

        # 笔记列表
        self.notes_list = QListWidget()
        self.notes_list.setStyleSheet('''
            QListWidget {
                border: 1px solid #ddd;
                border-radius: 5px;
                background-color: white;
                padding: 5px;
            }
            QListWidget::item {
                padding: 10px;
                border-bottom: 1px solid #eee;
                border-radius: 3px;
            }
            QListWidget::item:selected {
                background-color: #3498db;
                color: white;
            }
            QListWidget::item:hover {
                background-color: #ecf0f1;
            }
        ''')
        self.notes_list.itemClicked.connect(self.on_note_selected)
        layout.addWidget(self.notes_list)

        # 按钮组
        btn_layout = QHBoxLayout()

        new_btn = QPushButton('➕ 新建')
        new_btn.clicked.connect(self.create_new_note)
        new_btn.setObjectName('primaryBtn')

        delete_btn = QPushButton('🗑️ 删除')
        delete_btn.clicked.connect(self.delete_selected_note)
        delete_btn.setObjectName('dangerBtn')

        btn_layout.addWidget(new_btn)
        btn_layout.addWidget(delete_btn)

        layout.addLayout(btn_layout)

        return panel

    def create_right_panel(self):
        """创建右侧面板"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(10)

        # 创建标签页
        self.tab_widget = QTabWidget()
        self.tab_widget.setStyleSheet('''
            QTabWidget::pane {
                border: 1px solid #ddd;
                border-radius: 5px;
                background-color: white;
            }
            QTabBar::tab {
                padding: 10px 20px;
                margin-right: 2px;
                border: 1px solid #ddd;
                border-bottom: none;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
                background-color: #ecf0f1;
            }
            QTabBar::tab:selected {
                background-color: white;
                border-bottom: 2px solid #3498db;
            }
        ''')

        # 录音标签页
        record_tab = self.create_record_tab()
        self.tab_widget.addTab(record_tab, '🎤 语音录入')

        # 编辑标签页
        edit_tab = self.create_edit_tab()
        self.tab_widget.addTab(edit_tab, '✏️ 编辑笔记')

        # 思维导图标签页
        mindmap_tab = self.create_mindmap_tab()
        self.tab_widget.addTab(mindmap_tab, '🧠 思维导图')

        layout.addWidget(self.tab_widget)

        return panel

    def create_record_tab(self):
        """创建录音标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)

        # 标题输入
        title_group = QGroupBox('笔记标题')
        title_layout = QVBoxLayout()
        self.title_input = QLineEdit()
        self.title_input.setPlaceholderText('请输入笔记标题（可选，不填将自动生成）')
        self.title_input.setStyleSheet('''
            QLineEdit {
                padding: 10px;
                font-size: 14px;
                border: 2px solid #ddd;
                border-radius: 5px;
            }
            QLineEdit:focus {
                border: 2px solid #3498db;
            }
        ''')
        title_layout.addWidget(self.title_input)
        title_group.setLayout(title_layout)
        layout.addWidget(title_group)

        # 录音控制
        record_group = QGroupBox('语音录制')
        record_layout = QVBoxLayout()

        self.record_status = QLabel('点击"开始录音"按钮开始录制')
        self.record_status.setAlignment(Qt.AlignCenter)
        self.record_status.setStyleSheet('''
            QLabel {
                padding: 20px;
                font-size: 14px;
                color: #7f8c8d;
                background-color: #ecf0f1;
                border-radius: 5px;
            }
        ''')
        record_layout.addWidget(self.record_status)

        # 进度条
        self.record_progress = QProgressBar()
        self.record_progress.setVisible(False)
        self.record_progress.setStyleSheet('''
            QProgressBar {
                border: 2px solid #ddd;
                border-radius: 5px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #3498db;
            }
        ''')
        record_layout.addWidget(self.record_progress)

        # 控制按钮
        btn_layout = QHBoxLayout()

        self.start_record_btn = QPushButton('🎙️ 开始录音')
        self.start_record_btn.setObjectName('primaryBtn')
        self.start_record_btn.clicked.connect(self.start_recording)

        self.stop_record_btn = QPushButton('⏹️ 停止录音')
        self.stop_record_btn.setObjectName('dangerBtn')
        self.stop_record_btn.setEnabled(False)
        self.stop_record_btn.clicked.connect(self.stop_recording)

        btn_layout.addWidget(self.start_record_btn)
        btn_layout.addWidget(self.stop_record_btn)

        record_layout.addLayout(btn_layout)
        record_group.setLayout(record_layout)
        layout.addWidget(record_group)

        # 识别结果
        result_group = QGroupBox('识别结果')
        result_layout = QVBoxLayout()

        self.recognized_text = QTextEdit()
        self.recognized_text.setPlaceholderText('语音识别结果将显示在这里...')
        self.recognized_text.setStyleSheet('''
            QTextEdit {
                border: 2px solid #ddd;
                border-radius: 5px;
                padding: 10px;
                font-size: 13px;
                line-height: 1.6;
            }
            QTextEdit:focus {
                border: 2px solid #3498db;
            }
        ''')
        result_layout.addWidget(self.recognized_text)

        result_group.setLayout(result_layout)
        layout.addWidget(result_group)

        # 保存按钮
        action_layout = QHBoxLayout()
        import_img_btn = QPushButton('🖼️ 图片识别文字')
        import_img_btn.clicked.connect(self.import_image_for_ocr)
        save_btn = QPushButton('💾 保存笔记')
        save_btn.setObjectName('successBtn')
        save_btn.clicked.connect(self.save_note)
        action_layout.addWidget(import_img_btn)
        action_layout.addWidget(save_btn)
        layout.addLayout(action_layout)

        self.ocr_engine_label = QLabel('OCR引擎状态：检测中...')
        self.ocr_engine_label.setStyleSheet('color: #2c3e50; font-size: 12px; padding: 2px 4px;')
        layout.addWidget(self.ocr_engine_label)

        # 任务进度
        progress_group = QGroupBox('任务进度')
        progress_layout = QVBoxLayout()
        self.task_progress = QProgressBar()
        self.task_progress.setRange(0, 100)
        self.task_progress.setValue(0)
        self.task_progress_log = QTextEdit()
        self.task_progress_log.setReadOnly(True)
        self.task_progress_log.setMaximumHeight(120)
        self.task_progress_log.setPlaceholderText('任务进度会依次显示在这里...')
        progress_layout.addWidget(self.task_progress)
        progress_layout.addWidget(self.task_progress_log)
        progress_group.setLayout(progress_layout)
        layout.addWidget(progress_group)

        layout.addStretch()

        return tab

    def refresh_ocr_engine_status(self):
        """刷新OCR引擎可用状态"""
        engine = OCRProcessor.detect_available_engine()
        if hasattr(self, "ocr_engine_label"):
            if engine == "不可用":
                self.ocr_engine_label.setText("OCR引擎状态：❌ 未检测到可用OCR（请安装Tesseract或EasyOCR）")
                self.ocr_engine_label.setStyleSheet('color: #c0392b; font-size: 12px; padding: 2px 4px;')
            elif engine == "Tesseract":
                self.ocr_engine_label.setText("OCR引擎状态：✅ Tesseract（优先）")
                self.ocr_engine_label.setStyleSheet('color: #27ae60; font-size: 12px; padding: 2px 4px;')
            else:
                self.ocr_engine_label.setText("OCR引擎状态：✅ EasyOCR（回退）")
                self.ocr_engine_label.setStyleSheet('color: #2980b9; font-size: 12px; padding: 2px 4px;')

    def create_edit_tab(self):
        """创建编辑标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)
        layout.setContentsMargins(20, 20, 20, 20)

        # 笔记信息
        info_layout = QFormLayout()

        self.edit_id_label = QLabel()
        info_layout.addRow('ID:', self.edit_id_label)

        self.edit_created_label = QLabel()
        info_layout.addRow('创建时间:', self.edit_created_label)

        self.edit_updated_label = QLabel()
        info_layout.addRow('更新时间:', self.edit_updated_label)

        layout.addLayout(info_layout)

        # 关键词
        keywords_group = QGroupBox('关键词')
        keywords_layout = QVBoxLayout()
        self.keywords_display = QTextEdit()
        self.keywords_display.setMaximumHeight(80)
        self.keywords_display.setStyleSheet('''
            QTextEdit {
                border: 1px solid #ddd;
                border-radius: 5px;
                padding: 5px;
                background-color: #f8f9fa;
            }
        ''')
        keywords_layout.addWidget(self.keywords_display)
        keywords_group.setLayout(keywords_layout)
        layout.addWidget(keywords_group)

        # 内容编辑
        content_group = QGroupBox('笔记内容')
        content_layout = QVBoxLayout()
        self.content_editor = QTextEdit()
        self.content_editor.setStyleSheet('''
            QTextEdit {
                border: 2px solid #ddd;
                border-radius: 5px;
                padding: 10px;
                font-size: 13px;
                line-height: 1.6;
            }
            QTextEdit:focus {
                border: 2px solid #3498db;
            }
        ''')
        content_layout.addWidget(self.content_editor)
        content_group.setLayout(content_layout)
        layout.addWidget(content_group)

        # 操作按钮
        btn_layout = QHBoxLayout()

        update_btn = QPushButton('💾 更新笔记')
        update_btn.setObjectName('primaryBtn')
        update_btn.clicked.connect(self.update_current_note)

        export_txt_btn = QPushButton('📄 导出TXT')
        export_txt_btn.clicked.connect(lambda: self.export_note('txt'))

        export_json_btn = QPushButton('📋 导出JSON')
        export_json_btn.clicked.connect(lambda: self.export_note('json'))

        btn_layout.addWidget(update_btn)
        btn_layout.addWidget(export_txt_btn)
        btn_layout.addWidget(export_json_btn)

        layout.addLayout(btn_layout)

        return tab

    def create_mindmap_tab(self):
        """创建思维导图标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)
        layout.setContentsMargins(20, 20, 20, 20)

        # 思维导图显示区域
        self.mindmap_label = QLabel('思维导图将在这里显示')
        self.mindmap_label.setAlignment(Qt.AlignCenter)
        self.mindmap_label.setStyleSheet('''
            QLabel {
                border: 2px dashed #ddd;
                border-radius: 5px;
                padding: 20px;
                color: #95a5a6;
                font-size: 14px;
                background-color: #f8f9fa;
            }
        ''')
        self.mindmap_label.setMinimumSize(800, 600)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(self.mindmap_label)

        layout.addWidget(scroll_area)

        # 操作按钮
        btn_layout = QHBoxLayout()

        regenerate_btn = QPushButton('🔄 重新生成')
        regenerate_btn.clicked.connect(self.regenerate_mindmap)

        open_folder_btn = QPushButton('📂 打开文件夹')
        open_folder_btn.clicked.connect(self.open_mindmap_folder)

        btn_layout.addWidget(regenerate_btn)
        btn_layout.addWidget(open_folder_btn)

        layout.addLayout(btn_layout)

        return tab

    def get_stylesheet(self):
        """获取样式表"""
        return '''
            QMainWindow {
                background-color: #f5f6fa;
            }
            QPushButton {
                padding: 10px 20px;
                border: none;
                border-radius: 5px;
                font-size: 13px;
                font-weight: bold;
                background-color: #95a5a6;
                color: white;
                min-width: 100px;
            }
            QPushButton:hover {
                opacity: 0.8;
            }
            QPushButton:pressed {
                opacity: 0.6;
            }
            QPushButton:disabled {
                background-color: #bdc3c7;
                color: #7f8c8d;
            }
            QPushButton#primaryBtn {
                background-color: #3498db;
            }
            QPushButton#successBtn {
                background-color: #2ecc71;
            }
            QPushButton#dangerBtn {
                background-color: #e74c3c;
            }
            QGroupBox {
                font-weight: bold;
                font-size: 13px;
                border: 2px solid #ddd;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
                background-color: white;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #2c3e50;
            }
        '''

    def load_notes_list(self):
        """加载笔记列表"""
        self.notes_list.clear()
        notes = self.note_manager.get_all_notes()

        for note in sorted(notes, key=lambda x: x.created_at, reverse=True):
            item = QListWidgetItem()
            item.setText(f"{note.title}\n{note.created_at}")
            item.setData(Qt.UserRole, note.id)
            self.notes_list.addItem(item)

    def on_note_selected(self, item):
        """选择笔记"""
        note_id = item.data(Qt.UserRole)
        note = self.note_manager.get_note(note_id)

        if note:
            self.current_note = note
            self.display_note(note)

    def display_note(self, note):
        """显示笔记详情"""
        # 编辑标签页
        self.edit_id_label.setText(note.id)
        self.edit_created_label.setText(note.created_at)
        self.edit_updated_label.setText(note.updated_at)
        self.keywords_display.setText(', '.join(note.keywords))
        self.content_editor.setText(note.content)

        # 思维导图标签页
        if note.mindmap_file and os.path.exists(note.mindmap_file):
            self.display_mindmap(note.mindmap_file)
        else:
            self.mindmap_label.setText('暂无思维导图')

    def display_mindmap(self, mindmap_file):
        """显示思维导图"""
        try:
            pixmap = QPixmap(mindmap_file)
            if not pixmap.isNull():
                scaled_pixmap = pixmap.scaled(
                    self.mindmap_label.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )
                self.mindmap_label.setPixmap(scaled_pixmap)
                self.mindmap_label.setText('')
            else:
                self.mindmap_label.setText('无法加载思维导图')
        except Exception as e:
            self.mindmap_label.setText(f'加载失败: {str(e)}')

    def start_recording(self):
        """开始录音"""
        self.start_record_btn.setEnabled(False)
        self.stop_record_btn.setEnabled(True)
        self.record_status.setText('🔴 正在录音...')
        self.record_status.setStyleSheet('''
            QLabel {
                padding: 20px;
                font-size: 14px;
                color: #e74c3c;
                background-color: #fadbd8;
                border-radius: 5px;
            }
        ''')
        self.record_progress.setVisible(True)
        self.record_progress.setValue(0)

        self.record_thread = RecordThread()
        self.record_thread.recording_started.connect(self.on_recording_started)
        self.record_thread.recording_stopped.connect(self.on_recording_stopped)
        self.record_thread.error_occurred.connect(self.on_record_error)
        self.record_thread.start()

        # 模拟进度条
        self.progress_timer = QTimer()
        self.progress_timer.timeout.connect(self.update_progress)
        self.progress_timer.start(100)

    def stop_recording(self):
        """停止录音"""
        if self.record_thread:
            self.record_thread.stop()
            self.progress_timer.stop()

    def update_progress(self):
        """更新进度条"""
        current = self.record_progress.value()
        if current < 99:
            self.record_progress.setValue(current + 1)

    def on_recording_started(self):
        """录音开始回调"""
        pass

    def on_recording_stopped(self, audio_file):
        """录音停止回调"""
        self.start_record_btn.setEnabled(True)
        self.stop_record_btn.setEnabled(False)
        self.record_status.setText(f'✅ 录音已保存: {audio_file}')
        self.record_status.setStyleSheet('''
            QLabel {
                padding: 20px;
                font-size: 14px;
                color: #27ae60;
                background-color: #d5f4e6;
                border-radius: 5px;
            }
        ''')
        self.record_progress.setValue(100)

        # 自动开始识别
        self.recognize_audio(audio_file)

    def on_record_error(self, error_msg):
        """录音错误回调"""
        self.start_record_btn.setEnabled(True)
        self.stop_record_btn.setEnabled(False)
        self.record_status.setText(f'❌ 录音失败: {error_msg}')
        QMessageBox.critical(self, '错误', f'录音失败: {error_msg}')

    def recognize_audio(self, audio_file):
        """识别音频"""
        self.record_status.setText('🔄 正在识别语音...')

        self.recognize_thread = RecognizeThread(audio_file)
        self.recognize_thread.recognition_completed.connect(self.on_recognition_completed)
        self.recognize_thread.error_occurred.connect(self.on_recognize_error)
        self.recognize_thread.start()

    def on_recognition_completed(self, text):
        """识别完成回调"""
        if text:
            self.recognized_text.setText(text)
            self.record_status.setText('✅ 识别完成')

            # 自动提取关键词
            self.process_text(text)
        else:
            self.record_status.setText('❌ 识别失败，请重试')
            QMessageBox.warning(self, '警告', '语音识别失败，请检查网络连接或重试')

    def on_recognize_error(self, error_msg):
        """识别错误回调"""
        self.record_status.setText(f'❌ 识别错误: {error_msg}')
        QMessageBox.critical(self, '错误', f'识别失败: {error_msg}')

    def update_task_progress(self, task_name: str, current: int, total: int):
        """更新任务进度显示"""
        total = max(total, 1)
        percent = int((current / total) * 100)
        self.task_progress.setValue(percent)
        now = datetime.datetime.now().strftime('%H:%M:%S')
        self.task_progress_log.append(f"[{now}] {task_name} ({current}/{total})")

    def import_image_for_ocr(self):
        """选择图片并执行OCR"""
        image_file, _ = QFileDialog.getOpenFileName(
            self,
            '选择图片',
            '',
            '图片文件 (*.png *.jpg *.jpeg *.bmp *.webp)'
        )
        if not image_file:
            return

        self.update_task_progress("图片OCR识别开始", 1, 3)
        self.record_status.setText('🔄 正在识别图片文字...')
        self.ocr_thread = OCRThread(image_file)
        self.ocr_thread.ocr_completed.connect(self.on_ocr_completed)
        self.ocr_thread.error_occurred.connect(self.on_ocr_error)
        self.ocr_thread.start()

    def on_ocr_completed(self, text: str):
        """OCR完成回调"""
        if not text:
            self.update_task_progress("图片OCR识别完成（无文本）", 3, 3)
            QMessageBox.warning(self, '提示', '未从图片中识别到文字，请尝试更清晰图片')
            return
        self.recognized_text.setText(text)
        self.record_status.setText('✅ 图片文字识别完成')
        self.update_task_progress("图片OCR识别完成", 2, 3)
        self.process_text(text)

    def on_ocr_error(self, error_msg: str):
        self.update_task_progress("图片OCR识别失败", 3, 3)
        QMessageBox.critical(self, '错误', f'OCR识别失败: {error_msg}')

    def process_text(self, text):
        """处理文本"""
        self.update_task_progress("文本关键词/摘要提取", 3, 3)
        self.process_thread = ProcessThread(text)
        self.process_thread.processing_completed.connect(self.on_processing_completed)
        self.process_thread.error_occurred.connect(self.on_process_error)
        self.process_thread.start()

    def on_processing_completed(self, keywords, summary):
        """处理完成回调"""
        if keywords:
            self.record_status.setText(f'✅ 已提取关键词: {", ".join(keywords[:5])}')

    def on_process_error(self, error_msg):
        """处理错误回调"""
        QMessageBox.critical(self, '错误', f'文本处理失败: {error_msg}')

    def save_note(self):
        """保存笔记"""
        content = self.recognized_text.toPlainText()
        if not content:
            QMessageBox.warning(self, '警告', '没有可保存的内容')
            return

        self.task_progress.setValue(0)
        self.task_progress_log.clear()
        self.update_task_progress("准备保存笔记", 1, 5)

        title = self.title_input.text().strip()

        # 提取关键词
        processor = TextProcessor()
        keywords = processor.extract_keywords(content, top_k=10)
        self.update_task_progress("关键词提取完成", 2, 5)

        # 如果没有标题，使用第一个关键词
        if not title:
            title = keywords[0] if keywords else "未命名笔记"

        # 生成思维导图
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')

        QMessageBox.information(self, '提示', '正在生成思维导图，请稍候...')
        self.update_task_progress("启动AI思考与导图线程", 3, 5)

        self.mindmap_thread = MindMapThread(title, keywords, content, timestamp)
        self.mindmap_thread.progress_changed.connect(self.on_mindmap_progress)
        self.mindmap_thread.mindmap_generated.connect(
            lambda mf: self.on_mindmap_generated(mf, title, content, keywords)
        )
        self.mindmap_thread.error_occurred.connect(self.on_mindmap_error)
        self.mindmap_thread.start()

    def on_mindmap_progress(self, task_name: str, current: int, total: int):
        """导图生成任务进度"""
        mapped_current = 3 + current
        mapped_total = 6  # 准备+关键词+启动线程+3个子步骤
        self.update_task_progress(task_name, mapped_current, mapped_total)

    def on_mindmap_generated(self, mindmap_file, title, content, keywords):
        """思维导图生成完成"""
        self.update_task_progress("写入笔记数据库", 5, 5)
        note = self.note_manager.create_note(
            title=title,
            content=content,
            keywords=keywords,
            mindmap_file=mindmap_file
        )

        self.current_note = note
        self.load_notes_list()

        QMessageBox.information(self, '成功', f'笔记 "{title}" 已保存！')

        # 清空表单
        self.title_input.clear()
        self.recognized_text.clear()
        self.record_status.setText('点击"开始录音"按钮开始录制')
        self.record_status.setStyleSheet('''
            QLabel {
                padding: 20px;
                font-size: 14px;
                color: #7f8c8d;
                background-color: #ecf0f1;
                border-radius: 5px;
            }
        ''')
        self.record_progress.setVisible(False)
        self.task_progress.setValue(100)

        # 切换到编辑标签页
        self.tab_widget.setCurrentIndex(1)
        self.display_note(note)

    def on_mindmap_error(self, error_msg):
        """思维导图生成错误"""
        self.update_task_progress("导图生成失败", 5, 5)
        QMessageBox.critical(self, '错误', f'思维导图生成失败: {error_msg}')

    def create_new_note(self):
        """创建新笔记"""
        self.title_input.clear()
        self.recognized_text.clear()
        self.content_editor.clear()
        self.keywords_display.clear()
        self.current_note = None
        self.tab_widget.setCurrentIndex(0)

    def delete_selected_note(self):
        """删除选中的笔记"""
        current_item = self.notes_list.currentItem()
        if not current_item:
            QMessageBox.warning(self, '警告', '请先选择要删除的笔记')
            return

        note_id = current_item.data(Qt.UserRole)
        note = self.note_manager.get_note(note_id)

        if not note:
            return

        reply = QMessageBox.question(
            self, '确认删除',
            f'确定要删除笔记 "{note.title}" 吗？',
            QMessageBox.Yes | QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            if self.note_manager.delete_note(note_id):
                self.load_notes_list()
                self.content_editor.clear()
                self.keywords_display.clear()
                QMessageBox.information(self, '成功', '笔记已删除')

    def update_current_note(self):
        """更新当前笔记"""
        if not self.current_note:
            QMessageBox.warning(self, '警告', '请先选择要更新的笔记')
            return

        content = self.content_editor.toPlainText()
        title = self.title_input.text().strip() or self.current_note.title

        # 重新提取关键词
        processor = TextProcessor()
        keywords = processor.extract_keywords(content, top_k=10)

        self.note_manager.update_note(
            self.current_note.id,
            title=title,
            content=content,
            keywords=keywords
        )

        self.current_note = self.note_manager.get_note(self.current_note.id)
        self.load_notes_list()
        self.display_note(self.current_note)

        QMessageBox.information(self, '成功', '笔记已更新')

    def export_note(self, format):
        """导出笔记"""
        if not self.current_note:
            QMessageBox.warning(self, '警告', '请先选择要导出的笔记')
            return

        filepath = self.note_manager.export_note(self.current_note.id, format)
        if filepath:
            QMessageBox.information(self, '成功', f'笔记已导出到:\n{filepath}')
        else:
            QMessageBox.critical(self, '错误', '导出失败')

    def search_notes(self):
        """搜索笔记"""
        query = self.search_input.text().strip()
        if not query:
            self.load_notes_list()
            return

        self.notes_list.clear()
        results = self.note_manager.search_notes(query)

        for note in sorted(results, key=lambda x: x.created_at, reverse=True):
            item = QListWidgetItem()
            item.setText(f"{note.title}\n{note.created_at}")
            item.setData(Qt.UserRole, note.id)
            self.notes_list.addItem(item)

    def regenerate_mindmap(self):
        """重新生成思维导图"""
        if not self.current_note:
            QMessageBox.warning(self, '警告', '请先选择笔记')
            return

        content = self.content_editor.toPlainText()
        title = self.current_note.title
        keywords = self.current_note.keywords
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        self.task_progress_log.clear()
        self.task_progress.setValue(0)
        self.update_task_progress("开始重新生成导图", 1, 4)

        self.mindmap_thread = MindMapThread(title, keywords, content, timestamp)
        self.mindmap_thread.progress_changed.connect(self.on_regenerate_progress)
        self.mindmap_thread.mindmap_generated.connect(self.on_mindmap_regenerated)
        self.mindmap_thread.error_occurred.connect(self.on_mindmap_error)
        self.mindmap_thread.start()

    def on_regenerate_progress(self, task_name: str, current: int, total: int):
        mapped_current = 1 + current
        mapped_total = 4
        self.update_task_progress(task_name, mapped_current, mapped_total)

    def on_mindmap_regenerated(self, mindmap_file):
        """重新生成思维导图完成"""
        self.note_manager.update_note(self.current_note.id, mindmap_file=mindmap_file)
        self.current_note = self.note_manager.get_note(self.current_note.id)
        self.display_mindmap(mindmap_file)
        self.update_task_progress("重新生成完成", 4, 4)
        QMessageBox.information(self, '成功', '思维导图已重新生成')

    def open_mindmap_folder(self):
        """打开思维导图文件夹"""
        folder = 'mindmaps'
        if os.path.exists(folder):
            os.startfile(folder)
        else:
            QMessageBox.warning(self, '警告', '思维导图文件夹不存在')

    def closeEvent(self, event):
        """关闭事件"""
        if self.record_thread and self.record_thread.isRunning():
            self.record_thread.stop()
        event.accept()


def main():
    """主函数"""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
