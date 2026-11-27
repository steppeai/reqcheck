"""Чтение проверяемого документа: PDF, Markdown/текст, DOCX.

Документ приводится к списку пронумерованных строк. Номера строк — единая система
координат агента: на них ссылается модель и по ним отчёт указывает место дефекта.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


class DocumentError(Exception):
    """Документ не удалось прочитать."""


@dataclass
class Line:
    no: int
    text: str
    page: int | None = None


@dataclass
class Document:
    path: Path
    fmt: str
    lines: list[Line]
    sha256: str
    size: int
    title: str
    pages: int | None = None

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    @property
    def content_lines(self) -> list[Line]:
        return [line for line in self.lines if line.text.strip()]

    def numbered(self, start: int | None = None, end: int | None = None) -> str:
        """Текст с префиксами `L012| ` — в таком виде документ видит модель."""
        width = max(3, len(str(len(self.lines))))
        out = []
        for line in self.lines:
            if start is not None and line.no < start:
                continue
            if end is not None and line.no > end:
                break
            if line.text.strip():
                out.append(f"L{line.no:0{width}d}| {line.text}")
        return "\n".join(out)

    def slice_text(self, start: int, end: int) -> str:
        return "\n".join(
            line.text for line in self.lines if start <= line.no <= end and line.text.strip()
        )

    def page_of(self, line_no: int | None) -> int | None:
        if line_no is None or not 1 <= line_no <= len(self.lines):
            return None
        return self.lines[line_no - 1].page


def load_document(path: str | Path) -> Document:
    path = Path(path)
    if not path.is_file():
        raise DocumentError(f"Файл не найден: {path}")
    raw = path.read_bytes()
    if not raw.strip():
        raise DocumentError(f"Файл пуст: {path}")

    ext = path.suffix.lower()
    pages: int | None = None
    meta_title = ""
    if ext == ".pdf" or raw[:5] == b"%PDF-":
        fmt = "pdf"
        rows, pages, meta_title = _read_pdf(path)
    elif ext == ".docx":
        fmt = "docx"
        rows = [(text, None) for text in _read_docx(path)]
    else:
        fmt = "markdown" if ext in {".md", ".markdown"} else "text"
        rows = [(text, None) for text in _decode(raw).splitlines()]

    lines = [Line(no=i, text=text.rstrip(), page=page) for i, (text, page) in enumerate(rows, 1)]
    if not any(line.text.strip() for line in lines):
        raise DocumentError(
            f"В файле {path.name} не найден текст. Если это скан, нужен PDF с текстовым слоем."
        )
    return Document(
        path=path,
        fmt=fmt,
        lines=lines,
        sha256=hashlib.sha256(raw).hexdigest(),
        size=len(raw),
        title=_guess_title(lines, meta_title, path),
        pages=pages,
    )


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _read_pdf(path: Path) -> tuple[list[tuple[str, int]], int, str]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise DocumentError("Для чтения PDF установите зависимости: pip install -r requirements.txt") from exc
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            reader.decrypt("")
        page_texts = [_extract_page(page) for page in reader.pages]
        meta_title = str((reader.metadata or {}).get("/Title") or "").strip()
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"Не удалось прочитать PDF {path.name}: {exc}") from exc

    rows: list[tuple[str, int]] = []
    for page_no, text in enumerate(page_texts, 1):
        for line in text.splitlines():
            line = re.sub(r"[ \t]{3,}", "   ", line.replace(" ", " ")).rstrip()
            if line.strip():
                rows.append((line, page_no))
    return rows, len(page_texts), meta_title


def _extract_page(page) -> str:
    """Текст страницы. Режим layout сохраняет колонки таблиц; plain — запасной."""
    plain = ""
    try:
        plain = page.extract_text() or ""
    except Exception:
        plain = ""
    try:
        layout = page.extract_text(extraction_mode="layout") or ""
    except Exception:
        layout = ""
    # layout иногда «рассыпает» слова по буквам — тогда надёжнее plain
    if layout.strip() and _word_quality(layout) >= _word_quality(plain) * 0.9:
        return layout
    return plain


def _word_quality(text: str) -> float:
    words = re.findall(r"\w+", text)
    if not words:
        return 0.0
    return sum(len(w) for w in words) / len(words)


def _read_docx(path: Path) -> list[str]:
    try:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover
        raise DocumentError("Для чтения DOCX установите зависимости: pip install -r requirements.txt") from exc
    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise DocumentError(f"Не удалось прочитать DOCX {path.name}: {exc}") from exc

    out: list[str] = []
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = (paragraph.style.name or "") if paragraph.style is not None else ""
            match = re.match(r"(?:Heading|Заголовок)\s*(\d)", style)
            if match:
                text = "#" * int(match.group(1)) + " " + text
            elif style.lower().startswith("title"):
                text = "# " + text
            elif "list" in style.lower() or "список" in style.lower():
                text = "* " + text
            out.extend(text.splitlines())
        elif tag == "tbl":
            for row in Table(child, document).rows:
                cells: list[str] = []
                seen: set[int] = set()
                for cell in row.cells:  # объединённые ячейки python-docx отдаёт повторно
                    if id(cell._tc) in seen:
                        continue
                    seen.add(id(cell._tc))
                    cells.append(" ".join(cell.text.split()))
                out.append("| " + " | ".join(cells) + " |")
    return out


def _guess_title(lines: list[Line], meta_title: str, path: Path) -> str:
    for line in lines:
        match = re.match(r"\s*#\s+(.+)", line.text)
        if match:
            return match.group(1).strip(" #*")
    generic = r"(untitled|документ\s*\d*|document\s*\d*|.*\.(html?|docx?|pdf|md|txt|rtf|odt))"
    if meta_title and not re.fullmatch(generic, meta_title, re.I):
        return meta_title
    for line in lines:
        text = line.text.strip(" #*|\t")
        if text:
            return text[:120]
    return path.stem
