import os
import re
from collections import Counter
from typing import Dict, List

import jieba
import jieba.analyse


class TextProcessor:
    """文本处理器"""

    def __init__(self, stop_words_file=None):
        if stop_words_file and os.path.exists(stop_words_file):
            jieba.analyse.set_stop_words(stop_words_file)

    def extract_keywords(self, text: str, top_k: int = 10) -> List[str]:
        keywords_tfidf = jieba.analyse.extract_tags(text, topK=top_k, withWeight=False)
        keywords_textrank = jieba.analyse.textrank(text, topK=top_k, withWeight=False)
        return list(set(keywords_tfidf + keywords_textrank))[:top_k]

    def segment_text(self, text: str) -> List[str]:
        words = jieba.lcut(text)
        return [w for w in words if len(w.strip()) > 1 and w.strip().isalnum()]

    def get_word_frequency(self, text: str, top_n: int = 20) -> Dict[str, int]:
        words = self.segment_text(text)
        word_freq = Counter(words)
        return dict(word_freq.most_common(top_n))

    def summarize_text(self, text: str, sentence_count: int = 3) -> str:
        if not text.strip():
            return ""
        sentences = re.split(r"(?<=[。！？!?])", text)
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
