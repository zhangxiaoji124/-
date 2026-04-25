import os

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    import easyocr
except Exception:
    easyocr = None


class OCRProcessor:
    """图像文字识别器"""
    _easyocr_reader = None

    @staticmethod
    def detect_available_engine() -> str:
        if pytesseract is not None:
            try:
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
        return "EasyOCR" if easyocr is not None else "不可用"

    def recognize_image_text(self, image_path: str) -> str:
        if Image is None:
            raise RuntimeError("OCR依赖未安装，请先安装 pillow")
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片不存在: {image_path}")

        if pytesseract is not None:
            try:
                if not getattr(pytesseract.pytesseract, "tesseract_cmd", ""):
                    for exe_path in [
                        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                    ]:
                        if os.path.exists(exe_path):
                            pytesseract.pytesseract.tesseract_cmd = exe_path
                            break
                image = Image.open(image_path)
                text = pytesseract.image_to_string(image, lang="chi_sim+eng").strip()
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
            raise RuntimeError("未检测到可用OCR引擎。请安装Tesseract或EasyOCR")
        if OCRProcessor._easyocr_reader is None:
            OCRProcessor._easyocr_reader = easyocr.Reader(["ch_sim", "en"], gpu=False)
        result = OCRProcessor._easyocr_reader.readtext(image_path, detail=0, paragraph=True)
        return "\n".join([line.strip() for line in result if line.strip()])
