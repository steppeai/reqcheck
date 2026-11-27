"""HTML-версия отчёта: тот же текст, что в Markdown, но с оформлением и переходами.

Преобразователь понимает ровно то подмножество Markdown, которое выпускает report.py:
заголовки, таблицы, списки, цитаты, абзацы, **жирный**, _курсив_ и `код`.
Номера замечаний (F-012) и требований (R-005) становятся ссылками на свои карточки.
"""

from __future__ import annotations

import html
import re

_ID = re.compile(r"\b([FR]-\d{3,})\b")
_CELL_SPLIT = re.compile(r"(?<!\\)\|")

CSS = """
:root { --ink:#15233B; --ink2:#55647B; --rule:#D5DCE4; --live:#2440E8; --crit:#D11F3A; --major:#D98200; --ok:#12866A; }
* { box-sizing: border-box; }
body { margin: 0; background: #EEF1F5; color: var(--ink); font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 980px; margin: 0 auto; background: #fff; padding: 48px 56px 72px; }
h1 { font: 700 32px/1.2 Georgia, "PT Serif", serif; margin: 0 0 18px; }
h2 { font: 700 22px/1.3 Georgia, "PT Serif", serif; margin: 44px 0 14px; padding-top: 18px; border-top: 2px solid var(--ink); }
h3 { font-size: 17px; margin: 30px 0 10px; }
h4 { font-size: 16px; margin: 30px 0 8px; padding: 8px 12px; background: #F3F5F8; border-left: 4px solid var(--ink); scroll-margin-top: 12px; }
p { margin: 0 0 12px; scroll-margin-top: 12px; }
a { color: var(--live); text-decoration: none; font-variant-numeric: tabular-nums; }
a:hover { text-decoration: underline; }
:target { outline: 3px solid var(--live); outline-offset: 3px; }
code { font: 13px ui-monospace, "SF Mono", Menlo, monospace; background: #F3F5F8; padding: 1px 4px; border-radius: 3px; overflow-wrap: anywhere; }
blockquote { margin: 0 0 14px; padding: 10px 16px; border-left: 3px solid var(--ink); background: #F8F9FB; font: 16px/1.55 Georgia, "PT Serif", serif; }
blockquote p { margin: 0; }
ul, ol { margin: 0 0 14px; padding-left: 22px; }
li { margin-bottom: 5px; }
.wrap { overflow-x: auto; margin: 0 0 16px; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { border: 1px solid var(--rule); padding: 6px 9px; vertical-align: top; text-align: left; }
th { background: #F3F5F8; font-weight: 600; }
td.c, th.c { text-align: center; }
td.fail { color: var(--crit); font-weight: 700; }
td.pass { color: var(--ok); }
.sev-critical { color: var(--crit); font-weight: 600; }
.sev-major { color: #A86400; font-weight: 600; }
@media (max-width: 760px) { main { padding: 24px 18px 48px; } }
@media print {
  body { background: #fff; font-size: 11.5px; }
  main { max-width: none; padding: 0; }
  h2 { break-after: avoid; } h3, h4 { break-after: avoid; }
  blockquote, li, tr { break-inside: avoid; }
  a { color: inherit; }
  table { font-size: 10px; }
  :target { outline: none; }
}
"""


def _inline(text: str, skip: str = "") -> str:
    """Экранирует текст и оформляет код, жирный, курсив и ссылки на номера. skip — номер, который не связывать."""
    codes: list[str] = []

    def stash(match: re.Match) -> str:
        codes.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"\x00{len(codes) - 1}\x00"

    # код вынимается первым: внутри него ничего не оформляется, а жирный может его охватывать
    piece = re.sub(r"`([^`]*)`", stash, text)
    piece = html.escape(piece.replace("\\|", "|"), quote=False)
    piece = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", piece)
    piece = re.sub(r"(?<![\w*])_(?=\S)(.+?)(?<=\S)_(?![\w])", r"<em>\1</em>", piece)
    piece = _ID.sub(lambda m: m.group(1) if m.group(1) == skip else f'<a href="#{m.group(1)}">{m.group(1)}</a>', piece)
    piece = re.sub(r"\b(критичный)\b", r'<span class="sev-critical">\1</span>', piece)
    piece = re.sub(r"\b(существенный)\b", r'<span class="sev-major">\1</span>', piece)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], piece)


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in _CELL_SPLIT.split(line.strip())[1:-1]]


def _table(rows: list[str]) -> str:
    header = _cells(rows[0])
    align = [":---:" in cell for cell in _cells(rows[1])] if len(rows) > 1 else []
    out = ['<div class="wrap"><table><thead><tr>']
    for i, cell in enumerate(header):
        out.append(f'<th{" class=c" if i < len(align) and align[i] else ""}>{_inline(cell)}</th>')
    out.append("</tr></thead><tbody>")
    for row in rows[2:]:
        out.append("<tr>")
        for i, cell in enumerate(_cells(row)):
            classes = ["c"] if i < len(align) and align[i] else []
            if cell == "✗":
                classes.append("fail")
            elif cell == "✓":
                classes.append("pass")
            attr = f' class="{" ".join(classes)}"' if classes else ""
            out.append(f"<td{attr}>{_inline(cell)}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def to_html(markdown: str, title: str = "Отчёт о проверке требований") -> str:
    lines = markdown.splitlines()
    body: list[str] = []
    seen: set[str] = set()          # номера, для которых уже есть якорь-определение
    i = 0

    def anchor(text: str) -> tuple[str, str]:
        """Если строка открывает карточку («R-005 · …» или «**F-012 · …»), возвращает её номер и атрибут id."""
        match = re.match(r"(?:\*\*F|[FR])-\d{3,}\b", text)
        match = re.match(r"(?:\*\*)?([FR]-\d{3,})", text) if match else None
        if match and match.group(1) not in seen:
            seen.add(match.group(1))
            return match.group(1), f' id="{match.group(1)}"'
        return "", ""

    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = line[level:].strip()
            own, attr = anchor(text) if level == 4 else ("", "")
            body.append(f"<h{level}{attr}>{_inline(text, own)}</h{level}>")
            i += 1
        elif line.startswith("|"):
            start = i
            while i < len(lines) and lines[i].startswith("|"):
                i += 1
            body.append(_table(lines[start:i]))
        elif line.startswith(">"):
            quote = []
            while i < len(lines) and lines[i].startswith(">"):
                quote.append(_inline(lines[i][1:].strip()))
                i += 1
            body.append("<blockquote><p>" + "<br>".join(q for q in quote if q) + "</p></blockquote>")
        elif re.match(r"\s*(?:-|\d+\.)\s", line):
            ordered = re.match(r"\s*\d+\.\s", line) is not None
            items = []
            while i < len(lines) and re.match(r"\s*(?:-|\d+\.)\s", lines[i]):
                if (re.match(r"\s*\d+\.\s", lines[i]) is not None) != ordered:
                    break
                items.append("<li>" + _inline(re.sub(r"^\s*(?:-|\d+\.)\s+", "", lines[i])) + "</li>")
                i += 1
            tag = "ol" if ordered else "ul"
            body.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
        else:
            start = i
            while i < len(lines) and lines[i].strip() and not re.match(r"(#|\||>|\s*(?:-|\d+\.)\s)", lines[i]):
                i += 1
            chunk = lines[start:i]
            own, attr = anchor(chunk[0])
            pieces = []
            for n, text in enumerate(chunk):
                pieces.append(_inline(text.rstrip(), own if n == 0 else ""))
                if n + 1 < len(chunk):
                    pieces.append("<br>" if text.endswith("  ") else " ")
            body.append(f"<p{attr}>" + "".join(pieces) + "</p>")

    page = "\n".join(body)
    # ссылки на номера, у которых карточки нет (например, отклонённые замечания), остаются обычным текстом
    page = re.sub(r'<a href="#([FR]-\d+)">\1</a>', lambda m: m.group(0) if m.group(1) in seen else m.group(1), page)
    return (
        '<!doctype html>\n<html lang="ru">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n<style>{CSS}</style>\n</head>\n<body>\n<main>\n{page}\n</main>\n</body>\n</html>\n"
    )
