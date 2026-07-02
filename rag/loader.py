import os
from pathlib import Path
from utils.logger import get_logger

logger = get_logger(__name__)


def load_document(filepath: str) -> str:
    """
    Load text from PDF, DOCX, or TXT file.
    Returns raw text string.
    """
    path = Path(filepath)
    ext = path.suffix.lower()

    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    if ext == ".pdf":
        return _load_pdf(filepath)
    elif ext == ".docx":
        return _load_docx(filepath)
    elif ext == ".txt":
        return _load_txt(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: pdf, docx, txt")


def _load_pdf(filepath: str) -> str:
    try:
        from langchain_community.document_loaders import PyPDFLoader
        loader = PyPDFLoader(filepath)
        pages = loader.load()
        if not pages:
            raise ValueError("PDF is empty or could not be parsed.")
        text = "\n\n".join(p.page_content for p in pages if p.page_content.strip())
        logger.info("PDF loaded: %s | pages=%d | chars=%d", filepath, len(pages), len(text))
        return text
    except ImportError:
        raise ImportError("Run: pip install langchain-community pypdf")
    except Exception as exc:
        logger.error("PDF load failed: %s | error=%s", filepath, exc)
        raise RuntimeError(f"Corrupted or unreadable PDF: {exc}")


def _load_docx(filepath: str) -> str:
    try:
        from langchain_community.document_loaders import Docx2txtLoader
        loader = Docx2txtLoader(filepath)
        docs = loader.load()
        if not docs:
            raise ValueError("DOCX is empty.")
        text = "\n\n".join(d.page_content for d in docs if d.page_content.strip())
        logger.info("DOCX loaded: %s | chars=%d", filepath, len(text))
        return text
    except ImportError:
        raise ImportError("Run: pip install langchain-community docx2txt")
    except Exception as exc:
        logger.error("DOCX load failed: %s | error=%s", filepath, exc)
        raise RuntimeError(f"Corrupted or unreadable DOCX: {exc}")


def _load_txt(filepath: str) -> str:
    try:
        from langchain_community.document_loaders import TextLoader
        loader = TextLoader(filepath, encoding="utf-8")
        docs = loader.load()
        if not docs:
            raise ValueError("TXT file is empty.")
        text = "\n\n".join(d.page_content for d in docs if d.page_content.strip())
        logger.info("TXT loaded: %s | chars=%d", filepath, len(text))
        return text
    except ImportError:
        raise ImportError("Run: pip install langchain-community")
    except Exception as exc:
        logger.error("TXT load failed: %s | error=%s", filepath, exc)
        raise RuntimeError(f"Could not read TXT file: {exc}")