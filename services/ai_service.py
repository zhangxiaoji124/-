import json
import os
import re
from typing import Any, Dict, List, Optional

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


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
            self.client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        except Exception:
            self.client = None

    def build_outline(self, title: str, content: str, keywords: List[str]) -> Dict[str, Any]:
        if self.client:
            ai_outline = self._build_outline_by_ai(title, content, keywords)
            if ai_outline:
                return ai_outline
        return self._build_outline_by_rules(content, keywords)

    def _build_outline_by_ai(self, title: str, content: str, keywords: List[str]) -> Optional[Dict[str, Any]]:
        prompt = f"""
你是中文知识整理专家。请将给定内容整理为“中心主题-一级主题-二级要点”的层次导图结构。
只输出 JSON：
{{
  "summary": "一句话总览",
  "sections": [{{"topic":"一级主题","points":["二级要点1","二级要点2"]}}]
}}
标题：{title}
关键词：{", ".join(keywords)}
内容：{content[:2600]}
"""
        try:
            response = self.client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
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

    @staticmethod
    def _build_outline_by_rules(content: str, keywords: List[str]) -> Dict[str, Any]:
        sentences = re.split(r"[。！？!?；;\n]+", content)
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
