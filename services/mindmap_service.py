import math
import os
import textwrap
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib import font_manager


class MindMapGenerator:
    """思维导图生成器"""

    def __init__(self, output_dir="mindmaps"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._setup_chinese_font()

    def _setup_chinese_font(self):
        try:
            font_path = "C:/Windows/Fonts/simhei.ttf"
            if os.path.exists(font_path):
                font_prop = font_manager.FontProperties(fname=font_path)
                plt.rcParams["font.sans-serif"] = [font_prop.get_name()]
            else:
                plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
            plt.rcParams["axes.unicode_minus"] = False
        except Exception as exc:
            print(f"字体设置警告: {exc}")

    def generate_mindmap(
        self, title: str, keywords: List[str], content: str, output_filename: str, outline: Optional[Dict[str, Any]] = None
    ) -> str:
        if not output_filename.endswith(".png"):
            output_filename += ".png"
        output_path = os.path.join(self.output_dir, output_filename)
        G = nx.Graph()
        summary_text = ""
        if outline and outline.get("sections"):
            summary_text = outline.get("summary", "")
            G.add_node(title, level=0, label=title)
            for idx, section in enumerate(outline.get("sections", [])[:8]):
                topic = section.get("topic", f"主题{idx + 1}")
                topic_node = f"topic_{idx}_{topic}"
                G.add_node(topic_node, level=1, label=topic)
                G.add_edge(title, topic_node)
                for point_index, point in enumerate(section.get("points", [])[:4]):
                    point_node = f"point_{idx}_{point_index}"
                    G.add_node(point_node, level=2, label=self._truncate_text(point, 42))
                    G.add_edge(topic_node, point_node)
        else:
            G.add_node(title, level=0, label=title)
            for keyword in keywords[:8]:
                G.add_node(keyword, level=1, label=keyword)
                G.add_edge(title, keyword)
        self._draw_mindmap(G, title, output_path, summary_text)
        return output_path

    def _draw_mindmap(self, G, title: str, output_path: str, summary_text: str = ""):
        fig, _ = plt.subplots(figsize=(18, 12))
        fig.patch.set_facecolor("#f9fbff")
        pos = self._build_layered_layout(G)
        node_colors, node_sizes, labels = [], [], {}
        for node in G.nodes():
            level = G.nodes[node].get("level", 0)
            if level == 0:
                node_colors.append("#4A6FA5")
                node_sizes.append(5200)
                labels[node] = self._wrap_text(G.nodes[node].get("label", node), 10)
            elif level == 1:
                node_colors.append("#5AA9E6")
                node_sizes.append(3000)
                labels[node] = self._wrap_text(G.nodes[node].get("label", node), 10)
            else:
                node_colors.append("#7FC8A9")
                node_sizes.append(1700)
                labels[node] = self._wrap_text(G.nodes[node].get("label", node), 14)
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.95, linewidths=1.5, edgecolors="white")
        nx.draw_networkx_edges(G, pos, width=1.8, alpha=0.65, edge_color="#8d99ae")
        nx.draw_networkx_labels(G, pos, labels, font_size=9, font_family="sans-serif", font_weight="bold")
        plt.title(f"思维导图 - {title}", fontsize=18, fontweight="bold", color="#1f2d3d", pad=20)
        if summary_text:
            plt.figtext(0.5, 0.02, f"内容摘要：{self._truncate_text(summary_text, 120)}", ha="center", fontsize=11, color="#334e68")
        plt.axis("off")
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

    def _build_layered_layout(self, G):
        pos = {}
        center_nodes = [n for n, d in G.nodes(data=True) if d.get("level") == 0]
        level1_nodes = [n for n, d in G.nodes(data=True) if d.get("level") == 1]
        if center_nodes:
            pos[center_nodes[0]] = np.array([0.0, 0.0])
        self._place_nodes_on_circle(level1_nodes, radius=3.8, pos=pos)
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
    def _truncate_text(text: str, limit: int) -> str:
        return text if len(text) <= limit else text[: limit - 3] + "..."

    @staticmethod
    def _wrap_text(text: str, width: int) -> str:
        return "\n".join(textwrap.wrap(text, width=width)) if text else ""
