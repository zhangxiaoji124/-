# 智能语音笔记 + AI自动思维导图生成器

这是一个基于 `PyQt5` 的桌面应用，支持语音转文字、图片OCR识别文字、AI自动思考生成分层思维导图，并带有笔记管理、检索、导出能力。

## 功能清单

- 语音录制与自动语音识别（Google Speech Recognition）
- 文本关键词提取与摘要生成
- 图片 OCR 识别（`pytesseract` + `Pillow`）
- AI 自动模型思考（可选，基于 `OPENAI_API_KEY`）
- 分层思维导图生成（中心主题 / 一级主题 / 二级要点）
- 导图美化渲染（同心布局、分层配色、底部摘要卡片）
- 任务分步骤进度显示（进度条 + 日志）
- 笔记本地存储、搜索、更新、删除、导出（TXT/JSON）

---

## 分任务开发进度（已完成）

- [x] 任务 1：完善文本处理链路（关键词 + 摘要）
- [x] 任务 2：接入图片 OCR 识别能力
- [x] 任务 3：加入 AI 自动思考生成导图大纲
- [x] 任务 4：升级思维导图布局与视觉风格
- [x] 任务 5：增加任务进度显示（分步骤）
- [x] 任务 6：补充项目文档与使用说明

---

## 运行环境

- Python 3.9+
- Windows（推荐，已适配中文字体路径）

## 安装依赖

```bash
pip install pyqt5 pyaudio SpeechRecognition jieba networkx matplotlib numpy pillow pytesseract openai
```

> 说明：
> - `pytesseract` 还需要本机安装 [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)。
> - 如果未配置 `OPENAI_API_KEY`，AI思考会自动降级为本地规则整理，不影响导图生成。

---

## 启动方式

```bash
python "智能语音笔记+自动思维导图生成器.py"
```

## 使用流程

1. 在“语音录入”页录音，或点击“图片识别文字”导入图片。
2. 系统自动完成文本提取、关键词分析。
3. 点击“保存笔记”，系统执行 AI 思考并生成分层导图。
4. 在“思维导图”页查看导图，支持重新生成与打开导图目录。
5. 在“编辑笔记”页更新内容、导出 TXT/JSON。

---

## AI 模型配置（可选）

在系统环境变量中设置：

- `OPENAI_API_KEY`：你的 OpenAI API Key
- `OPENAI_MODEL`：可选，默认 `gpt-4o-mini`

示例（PowerShell）：

```powershell
setx OPENAI_API_KEY "your_api_key"
setx OPENAI_MODEL "gpt-4o-mini"
```

重新打开终端后生效。

---

## 目录说明（已模块化）

- `app.py`：应用主入口
- `ui/main_window.py`：界面层（现代化UI）
- `ui/threads.py`：后台线程（录音/识别/OCR/导图）
- `ui/styles.py`：统一样式（Vue3风格灵感）
- `services/voice_service.py`：语音录制与语音识别
- `services/text_service.py`：文本提取与摘要
- `services/ocr_service.py`：图片文字提取（OCR）
- `services/ai_service.py`：AI调用与结构化思考
- `services/mindmap_service.py`：思维导图生成与渲染
- `services/note_service.py`：笔记存储与导出
- `models/note.py`：数据模型
- `智能语音笔记+自动思维导图生成器.py`：兼容旧启动方式

---

## 注意事项

- 首次运行 OCR 前请确认 `tesseract` 已安装并可在命令行调用。
- 语音识别默认使用在线服务，网络不佳时可能失败。
- 导图节点较多时，建议先在文本中精简内容再生成以保证可读性。
