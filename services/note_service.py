import datetime
import json
import os
from dataclasses import asdict
from typing import Dict, List, Optional

from models.note import Note


class NoteManager:
    """笔记管理器"""

    def __init__(self, storage_dir="notes"):
        self.storage_dir = storage_dir
        self.notes_file = os.path.join(storage_dir, "notes_db.json")
        os.makedirs(storage_dir, exist_ok=True)
        self.notes: Dict[str, Note] = {}
        self._load_notes()

    def _load_notes(self):
        if os.path.exists(self.notes_file):
            try:
                with open(self.notes_file, "r", encoding="utf-8") as f:
                    for note_id, note_dict in json.load(f).items():
                        self.notes[note_id] = Note(**note_dict)
            except Exception as exc:
                print(f"加载笔记失败: {exc}")

    def _save_notes(self):
        try:
            notes_data = {nid: asdict(note) for nid, note in self.notes.items()}
            with open(self.notes_file, "w", encoding="utf-8") as f:
                json.dump(notes_data, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            print(f"保存笔记失败: {exc}")

    def create_note(self, title: str, content: str, keywords: List[str], audio_file: Optional[str] = None, mindmap_file: Optional[str] = None) -> Note:
        note_id = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        note = Note(note_id, title, content, keywords, now, now, audio_file, mindmap_file)
        self.notes[note_id] = note
        self._save_notes()
        return note

    def get_note(self, note_id: str) -> Optional[Note]:
        return self.notes.get(note_id)

    def get_all_notes(self) -> List[Note]:
        return list(self.notes.values())

    def search_notes(self, query: str) -> List[Note]:
        results = []
        for note in self.notes.values():
            if query.lower() in note.title.lower() or query.lower() in note.content.lower() or any(query.lower() in kw.lower() for kw in note.keywords):
                results.append(note)
        return results

    def update_note(self, note_id: str, **kwargs) -> Optional[Note]:
        note = self.notes.get(note_id)
        if not note:
            return None
        for key, value in kwargs.items():
            if hasattr(note, key):
                setattr(note, key, value)
        note.updated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._save_notes()
        return note

    def delete_note(self, note_id: str) -> bool:
        if note_id not in self.notes:
            return False
        note = self.notes[note_id]
        if note.audio_file and os.path.exists(note.audio_file):
            os.remove(note.audio_file)
        if note.mindmap_file and os.path.exists(note.mindmap_file):
            os.remove(note.mindmap_file)
        del self.notes[note_id]
        self._save_notes()
        return True

    def export_note(self, note_id: str, format="txt") -> Optional[str]:
        note = self.notes.get(note_id)
        if not note:
            return None
        if format == "txt":
            filepath = os.path.join(self.storage_dir, f"{note.title}_{note.id}.txt")
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(f"标题: {note.title}\n创建时间: {note.created_at}\n更新时间: {note.updated_at}\n")
                f.write(f"关键词: {', '.join(note.keywords)}\n{'='*50}\n\n{note.content}")
            return filepath
        if format == "json":
            filepath = os.path.join(self.storage_dir, f"{note.title}_{note.id}.json")
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(asdict(note), f, ensure_ascii=False, indent=2)
            return filepath
        return None
