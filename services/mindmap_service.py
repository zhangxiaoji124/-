import os
import textwrap
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch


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
        # 用显式树结构，保证层级清晰（根->一级->二级）
        nodes: Dict[str, Dict[str, Any]] = {}
        children: Dict[str, List[str]] = {}
        summary_text = ""
        if outline and outline.get("sections"):
            summary_text = outline.get("summary", "")
            root_id = "root"
            nodes[root_id] = {"level": 0, "label": title}
            children[root_id] = []
            for idx, section in enumerate(outline.get("sections", [])[:8]):
                topic = section.get("topic", f"主题{idx + 1}")
                topic_id = f"topic_{idx}"
                nodes[topic_id] = {"level": 1, "label": topic}
                children[topic_id] = []
                children[root_id].append(topic_id)
                for point_index, point in enumerate(section.get("points", [])[:4]):
                    point_id = f"point_{idx}_{point_index}"
                    # 二级要点不做强制截断，依靠自动换行与布局扩展
                    nodes[point_id] = {"level": 2, "label": (point or "").strip()}
                    children[topic_id].append(point_id)
        else:
            root_id = "root"
            nodes[root_id] = {"level": 0, "label": title}
            children[root_id] = []
            for keyword in keywords[:8]:
                topic_id = f"topic_{keyword}"
                nodes[topic_id] = {"level": 1, "label": keyword}
                children[topic_id] = []
                children[root_id].append(topic_id)

        self._draw_mindmap(nodes, children, root_id, title, output_path, summary_text)
        return output_path

    def _draw_mindmap(self, nodes, children, root_id: str, title: str, output_path: str, summary_text: str = ""):
        fig, ax = plt.subplots(figsize=(20, 12))
        fig.patch.set_facecolor("#f9fbff")
        style_by_level = {
            0: {"fc": "#4A6FA5", "ec": "#ffffff", "text_color": "white", "wrap": 12, "fontsize": 12},
            1: {"fc": "#5AA9E6", "ec": "#ffffff", "text_color": "white", "wrap": 14, "fontsize": 11},
            2: {"fc": "#E8F1FA", "ec": "#C3DAFE", "text_color": "#1f2d3d", "wrap": 26, "fontsize": 10},
        }

        # 预计算换行文本与“占用高度”，用于避免遮挡
        for node_id, meta in nodes.items():
            level = meta.get("level", 0)
            st = style_by_level.get(level, style_by_level[2])
            wrapped = self._wrap_text(meta.get("label", node_id), st["wrap"])
            line_count = max(1, wrapped.count("\n") + 1)
            # 用行数估算节点高度（单位：布局坐标系），让树布局按高度排布
            meta["_wrapped"] = wrapped
            meta["_lines"] = line_count
            meta["_font"] = st["fontsize"]
            meta["_height"] = 0.9 + 0.55 * line_count  # 经验值：1行~1.45，3行~2.55

        pos = self._tree_layout(children, nodes, root_id)

        # 先画节点（bbox 会自动随文字扩展，避免文字溢出）
        for node_id, meta in nodes.items():
            x, y = pos.get(node_id, (0.0, 0.0))
            level = meta.get("level", 0)
            st = style_by_level.get(level, style_by_level[2])
            label = meta.get("_wrapped") or self._wrap_text(meta.get("label", node_id), st["wrap"])
            fontsize = meta.get("_font", st["fontsize"])
            ax.annotate(
                label,
                xy=(x, y),
                ha="center",
                va="center",
                fontsize=fontsize,
                color=st["text_color"],
                bbox=dict(boxstyle="round,pad=0.55,rounding_size=0.25", fc=st["fc"], ec=st["ec"], lw=1.2),
            )

        # 再画连线（明确父子层级）
        for parent, childs in children.items():
            for c in childs:
                if parent not in pos or c not in pos:
                    continue
                (x1, y1) = pos[parent]
                (x2, y2) = pos[c]
                arrow = FancyArrowPatch(
                    (x1, y1),
                    (x2, y2),
                    arrowstyle="-",
                    mutation_scale=10,
                    lw=1.6,
                    color="#94a3b8",
                    alpha=0.8,
                    connectionstyle="arc3,rad=0.0",
                )
                ax.add_patch(arrow)

        plt.title(f"思维导图 - {title}", fontsize=18, fontweight="bold", color="#1f2d3d", pad=20)
        if summary_text:
            plt.figtext(
                0.5,
                0.02,
                f"内容摘要：{self._truncate_text(summary_text, 120)}",
                ha="center",
                fontsize=11,
                color="#334e68",
                bbox={"boxstyle": "round,pad=0.4", "facecolor": "#ffffff", "edgecolor": "#e2e8f0"},
            )
        ax.set_axis_off()
        ax.margins(0.35)
        plt.tight_layout(rect=[0, 0.06, 1, 1])
        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

    def _tree_layout(self, children: Dict[str, List[str]], nodes: Dict[str, Dict[str, Any]], root_id: str) -> Dict[str, tuple[float, float]]:
        """
        生成清晰的层级树布局：
        - x = 深度（从左到右）
        - y = 按子树叶子顺序分布（从上到下）
        """
        x_gap = 6.5
        y_pad = 0.8

        def is_leaf(n: str) -> bool:
            return not children.get(n)

        # 计算每个节点的“子树总高度”，用于分配纵向空间（避免节点遮挡）
        subtree_h: Dict[str, float] = {}

        def height_of(n: str) -> float:
            own_h = float(nodes.get(n, {}).get("_height", 1.6))
            if is_leaf(n):
                subtree_h[n] = own_h + y_pad
                return subtree_h[n]
            total = 0.0
            for c in children.get(n, []):
                total += height_of(c)
            subtree_h[n] = max(total, own_h + y_pad)
            return subtree_h[n]

        height_of(root_id)

        pos: Dict[str, tuple[float, float]] = {}
        cursor_y = 0.0

        def place(n: str, depth: int):
            nonlocal cursor_y
            if is_leaf(n):
                y = cursor_y
                cursor_y += subtree_h.get(n, 2.0)
                pos[n] = (depth * x_gap, y)
                return y

            child_ys = []
            for c in children.get(n, []):
                child_ys.append(place(c, depth + 1))
            y = float(sum(child_ys) / max(len(child_ys), 1))
            pos[n] = (depth * x_gap, y)
            return y

        place(root_id, 0)

        # 居中到 y=0 周围，让图更居中
        if pos:
            ys = [p[1] for p in pos.values()]
            center = (min(ys) + max(ys)) / 2.0
            pos = {k: (v[0], v[1] - center) for k, v in pos.items()}
        return pos

    @staticmethod
    def _truncate_text(text: str, limit: int) -> str:
        return text if len(text) <= limit else text[: limit - 3] + "..."

    @staticmethod
    def _wrap_text(text: str, width: int) -> str:
        return "\n".join(textwrap.wrap(text, width=width)) if text else ""
