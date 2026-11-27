"""Привязка цитат к тексту документа.

Модель возвращает цитаты, а агент сам находит их в документе и берёт текст по найденной
позиции. Так каждое замечание в отчёте указывает на реальное место, а цитата, которой
в документе нет, считается неподтверждённой.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from .loader import Document

_DROP = set("*`|#​‌‍﻿­\\")
_QUOTES = set("«»“”„‟\"'‘’‹›")
_DASHES = set("‐‑‒–—―−")
_ELLIPSIS = re.compile(r"\s*(?:\[\s*(?:\.\.\.|…)\s*\]|\.\.\.|…)\s*")
_FENCE_TAGS = {"json", "text", "bash", "sh", "http", "xml", "yaml"}
_LINE_PREFIX = re.compile(r"(?:^|(?<=\s))L\d{2,6}\|\s?")


def normalize(text: str) -> str:
    return "".join(ch for ch, _ in _normalize_pairs(text))


def _normalize_pairs(text: str):
    """Нормализованные символы и позиции их источника. Пробелы схлопнуты."""
    pending_space = False
    emitted = False
    for col, raw in enumerate(text):
        for ch in unicodedata.normalize("NFKC", raw).casefold():
            if ch in _DROP or ch in _QUOTES:
                continue
            if ch.isspace():
                pending_space = emitted
                continue
            if ch in _DASHES:
                ch = "-"
            elif ch == "ё":
                ch = "е"
            if pending_space:
                yield " ", col
                pending_space = False
            yield ch, col
            emitted = True


@dataclass
class Span:
    line_start: int
    line_end: int
    text: str  # текст документа в найденном месте
    exact: bool
    score: float = 1.0


class Locator:
    """Ищет цитату в документе: точно, с пропусками (…), затем нечётко."""

    FUZZY_THRESHOLD = 0.86

    def __init__(self, doc: Document):
        self.doc = doc
        chars: list[str] = []
        self._origin: list[tuple[int, int]] = []  # (индекс строки, колонка)
        self._lines = doc.content_lines
        self._line_norm: list[str] = []
        self._line_cols: list[list[int]] = []
        self._line_tokens: list[set[str]] = []
        for idx, line in enumerate(self._lines):
            pairs = list(_normalize_pairs(line.text))
            norm = "".join(ch for ch, _ in pairs)
            self._line_norm.append(norm)
            self._line_cols.append([col for _, col in pairs])
            self._line_tokens.append(set(re.findall(r"\w{3,}", norm)))
            if not pairs:
                continue
            if chars:
                chars.append(" ")
                self._origin.append((idx, pairs[0][1]))
            for ch, col in pairs:
                chars.append(ch)
                self._origin.append((idx, col))
        self._norm = "".join(chars)
        self._index_of = {line.no: idx for idx, line in enumerate(self._lines)}

    # ------------------------------------------------------------------ public
    def find(self, quote: str, hint: int | None = None) -> Span | None:
        quote = _LINE_PREFIX.sub("", quote or "")
        needle = normalize(quote)
        if len(needle) < 3:
            return None
        span = self._exact(needle, hint)
        if span:
            return span
        parts = [normalize(p) for p in _ELLIPSIS.split(quote)]
        parts = [p for p in parts if len(p) >= 6]
        if len(parts) > 1:
            span = self._sequence(parts, hint)
            if span:
                return span
        return self._fuzzy(needle, hint)

    def lines_span(self, start: int, end: int) -> Span | None:
        """Запасной вариант: текст по номерам строк, которые назвала модель."""
        if start > end:
            start, end = end, start
        picked = [line for line in self._lines if start <= line.no <= end]
        if not picked or end - start > 40:
            return None
        return Span(picked[0].no, picked[-1].no, "\n".join(l.text for l in picked), exact=False, score=0.0)

    # ----------------------------------------------------------------- private
    def _exact(self, needle: str, hint: int | None) -> Span | None:
        best: tuple[int, int] | None = None
        best_dist = None
        pos = self._norm.find(needle)
        while pos != -1:
            line_no = self._lines[self._origin[pos][0]].no
            dist = abs(line_no - hint) if hint else pos
            if best_dist is None or dist < best_dist:
                best, best_dist = (pos, pos + len(needle) - 1), dist
            if not hint:
                break
            pos = self._norm.find(needle, pos + 1)
        return self._span(best[0], best[1], exact=True) if best else None

    def _sequence(self, parts: list[str], hint: int | None) -> Span | None:
        first = self._exact(parts[0], hint)
        if not first:
            return None
        start = self._norm.find(parts[0])
        # позиция именно того вхождения, которое выбрано по подсказке
        while start != -1 and self._lines[self._origin[start][0]].no != first.line_start:
            start = self._norm.find(parts[0], start + 1)
        if start == -1:
            return None
        cursor = start + len(parts[0])
        end = cursor - 1
        for part in parts[1:]:
            pos = self._norm.find(part, cursor)
            if pos == -1 or pos - cursor > 1500:
                return None
            cursor = pos + len(part)
            end = cursor - 1
        return self._span(start, end, exact=True)

    def _fuzzy(self, needle: str, hint: int | None) -> Span | None:
        tokens = set(re.findall(r"\w{3,}", needle))
        if not tokens:
            return None
        overlap = sorted(
            ((len(tokens & t), idx) for idx, t in enumerate(self._line_tokens) if tokens & t),
            reverse=True,
        )
        candidates = {idx for _, idx in overlap[:12]}
        if hint:
            candidates |= {idx for idx, line in enumerate(self._lines) if abs(line.no - hint) <= 3}
        min_block = 4 if len(needle) >= 12 else 2
        best = None
        for idx in sorted(candidates):
            for first in (idx, idx - 1):
                if first < 0:
                    continue
                for count in (1, 2, 3, 4):
                    chunk = self._line_norm[first:first + count]
                    if len(chunk) < count:
                        break
                    text = " ".join(chunk)
                    blocks = [
                        b
                        for b in SequenceMatcher(None, needle, text, autojunk=False).get_matching_blocks()
                        if b.size >= min_block
                    ]
                    if not blocks:
                        continue
                    coverage = sum(b.size for b in blocks) / len(needle)
                    spread = (blocks[-1].b + blocks[-1].size - blocks[0].b) / len(needle)
                    score = coverage - 0.02 * (count - 1) - max(0.0, spread - 1.3) * 0.2
                    if best is None or score > best[0]:
                        best = (score, coverage, first, count, blocks[0].b, blocks[-1].b + blocks[-1].size - 1)
        if not best or best[1] < self.FUZZY_THRESHOLD or best[0] < self.FUZZY_THRESHOLD - 0.1:
            return None
        _, coverage, first, count, rel_start, rel_end = best
        # перевод относительных позиций в координаты строк
        offset = 0
        start_ref = end_ref = None
        for idx in range(first, first + count):
            length = len(self._line_norm[idx])
            if length and start_ref is None and rel_start < offset + length + 1:
                start_ref = (idx, min(length - 1, max(0, rel_start - offset)))
            if length and rel_end < offset + length + 1:
                end_ref = (idx, min(length - 1, max(0, rel_end - offset)))
                break
            offset += length + 1
        if start_ref is None or end_ref is None:
            return None
        return Span(
            self._lines[start_ref[0]].no,
            self._lines[end_ref[0]].no,
            self._original(
                start_ref[0],
                end_ref[0],
                self._line_cols[start_ref[0]][start_ref[1]],
                self._line_cols[end_ref[0]][end_ref[1]],
            ),
            exact=False,
            score=round(coverage, 3),
        )

    def _span(self, start: int, end: int, exact: bool) -> Span:
        (line_a, col_a), (line_b, col_b) = self._origin[start], self._origin[end]
        return Span(
            self._lines[line_a].no,
            self._lines[line_b].no,
            self._original(line_a, line_b, col_a, col_b),
            exact=exact,
        )

    def _original(self, line_a: int, line_b: int, col_a: int | None, col_b: int | None) -> str:
        pieces = []
        for idx in range(line_a, line_b + 1):
            text = self._lines[idx].text
            lo = col_a if (idx == line_a and col_a is not None) else 0
            hi = col_b + 1 if (idx == line_b and col_b is not None) else len(text)
            pieces.append(text[lo:hi])
        return "\n".join(pieces)


def tidy(text: str) -> str:
    """Цитата для показа в отчёте: без разметки Markdown, с сохранением слов документа."""
    out = []
    for line in (text or "").splitlines():
        if line.strip().startswith("```"):
            continue
        line = line.replace("**", "").replace("`", "")
        line = re.sub(r"^\s*(?:[*+-]|#{1,6})\s+", "", line)
        line = re.sub(r"\s*\|\s*", " | ", line).strip()
        line = re.sub(r"^(\|\s*)+|(\s*\|)+$", "", line).strip()
        line = re.sub(r"[ \t]{2,}", " ", line)
        if line and not re.fullmatch(r"[`:\-| ]+", line):
            out.append(line)
    if len(out) > 1 and out[0].lower() in _FENCE_TAGS:   # хвост от «```json» в начале цитаты
        out.pop(0)
    return "\n".join(out)
