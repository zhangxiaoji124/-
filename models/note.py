from dataclasses import dataclass
from typing import List, Optional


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
