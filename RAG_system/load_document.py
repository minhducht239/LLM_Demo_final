from pathlib import Path
import base64
import os
from functools import lru_cache

import pymupdf
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

load_dotenv()

@lru_cache(maxsize=1)
def get_client() -> ChatOpenAI:
    """OCR vision client, created on first use."""
    return ChatOpenAI(
        model_name="gpt-6-luna",
        temperature=0.0,
        max_tokens=4096,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )

OCR_PROMPT = (
    """
    OCR document's page in this image. Transcribe the text information exacly, keep headings, numbered items, bullet points, convert tables to markdown.Do not sumarize, do not translate, do not correct the text. If some part is unreadable, respond "I dont know" or "Information is not given or unclear". Return metadata of the page follow the schema ["text": text, "source": path.name, "page": i] wwith no explanation
    """
)

MIN_TEXT_CHARS = 20  # ít hơn ngưỡng này coi như trang scan/ảnh


def ocr_page(page: pymupdf.Page, dpi: int = 200) -> str:
    pix = page.get_pixmap(dpi=dpi)
    img_b64 = base64.b64encode(pix.tobytes("png")).decode()
    message = HumanMessage(content=[
        {"type": "text", "text": OCR_PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
    ])
    return get_client().invoke([message]).content


def load_document(data_dir: str) -> list[dict]:
    docs = []
    for path in Path(data_dir).rglob("*"):
        if path.suffix.lower() != ".pdf":
            continue
        with pymupdf.open(path) as pdf:
            for i, page in enumerate(pdf, start=1):
                text = page.get_text()
                if len(text.strip()) < MIN_TEXT_CHARS:
                    try:
                        text = ocr_page(page)
                    except Exception as e:
                        print(f"OCR lỗi {path.name} trang {i}: {e}")
                        continue
                if text.strip():
                    docs.append({"text": text, "source": path.name, "page": i})
    return docs
