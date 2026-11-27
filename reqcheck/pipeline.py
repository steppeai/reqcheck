"""Конвейер агента.

1. segment   — модель выделяет требования; агент сверяет каждую цитату с документом.
2. evaluate  — модель проверяет каждое требование по 9 критериям (пакетами).
3. check_set — модель проверяет набор целиком: противоречия, пропуски, трассируемость.
4. review    — модель рецензирует собственные замечания и формулирует итог.

После каждого шага ответы модели проходят детерминированную проверку: цитата, которой
нет в документе, не попадает в отчёт как подтверждённая.
"""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable

from . import prompts
from .criteria import BY_CODE, KINDS, REQ_CODES, SET_CODES, SET_FINDING_TYPES, SEVERITIES
from .evidence import Locator, normalize, tidy
from .lint import find_placeholders, lint_text
from .llm import LLMError, TruncatedError
from .loader import Document

FULL_CONTEXT_LIMIT = 60_000      # символов: до этого размера модель видит документ целиком
SEGMENT_CHUNK = 28_000           # символов на один запрос нарезки, если в документе нет заголовков
SEGMENT_SECTION = 2_500          # символов на запрос нарезки
SEGMENT_ECONOMY = 12_000         # то же в экономном режиме: меньше запросов
BATCH_CHARS = 300                # объём текста требований на пакет из трёх (обычный режим)
SEGMENT_DEPTH = 3                # сколько раз можно поделить часть пополам, если ответ не уместился
AUDIT_WAIT = 100.0               # секунд на самопроверку и оппонента: не успевшие части пропускаются
CHALLENGE_PACK = 3               # критичных замечаний в одном запросе к оппоненту
SEVERITY_RANK = {s: i for i, s in enumerate(SEVERITIES)}


@dataclass
class Evidence:
    quote: str
    line_start: int | None
    line_end: int | None
    verified: bool


@dataclass
class Finding:
    scope: str                    # "req" | "set"
    criterion: str
    severity: str
    problem: str
    fix: str
    req_ids: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    type: str = ""
    id: str = ""
    note: str = ""
    challenge: dict = field(default_factory=dict)   # решение оппонента: модель, статус, обоснование


@dataclass
class Requirement:
    id: str
    source_id: str | None
    section: str
    kind: str
    quote: str
    summary: str
    line_start: int
    line_end: int
    quote_exact: bool
    lint: list[dict] = field(default_factory=list)
    verdicts: dict[str, str] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    rewrite: str = ""
    evaluated: bool = False
    systemic: dict[str, str] = field(default_factory=dict)   # критерий -> ID общего замечания набора


class _SetJob:
    """Один запрос проверки набора: проход (линза) и номер модели в ансамбле."""

    def __init__(self, lens: str, member: int):
        self.lens = lens
        self.member = member
        self.data: dict | None = None
        self.error: LLMError | None = None
        self.done = threading.Event()


@dataclass
class Result:
    doc: Document
    requirements: list[Requirement]
    set_criteria: list[dict]
    set_findings: list[Finding]
    placeholders: list[dict]
    dropped: list[Finding]
    verdict: dict
    notes: list[str]
    seconds: float = 0.0

    @property
    def findings(self) -> list[Finding]:
        return [f for r in self.requirements for f in r.findings] + self.set_findings


class Agent:
    def __init__(
        self,
        llm,
        doc: Document,
        batch_size: int = 4,
        review: bool = True,
        concurrency: int = 4,
        ensemble: int = 1,
        ensemble_wait: float = 45.0,
        economy: bool = False,
        log: Callable[[str], None] | None = None,
        emit: Callable[[dict], None] | None = None,
    ):
        # Экономный режим — для моделей с суточным лимитом запросов (бесплатный Gemini):
        # те же агенты, но меньше и крупнее запросы, и больше времени на ответ.
        self.segment_limit = SEGMENT_ECONOMY if economy else SEGMENT_SECTION
        self.challenge_pack = 12 if economy else CHALLENGE_PACK
        self.audit_size = 60 if economy else 14
        self.review_wait = 300.0 if economy else AUDIT_WAIT
        self.emit = emit or (lambda event: None)
        self.llm = llm
        self.doc = doc
        self.batch_size = max(1, batch_size)
        self.concurrency = max(1, concurrency)
        self.ensemble = max(1, ensemble)
        self.ensemble_wait = ensemble_wait
        self._evaluated = threading.Event()
        self._evaluated.set()
        self.review_enabled = review
        self.log = log or (lambda message: None)
        self.locator = Locator(doc)
        self.requirements: list[Requirement] = []
        self.set_criteria: list[dict] = []
        self.set_findings: list[Finding] = []
        self.dropped: list[Finding] = []
        self.verdict: dict = {}
        self.notes: list[str] = []
        self.placeholders = find_placeholders(doc)

    # ------------------------------------------------------------------- run
    def run(self) -> Result:
        started = time.monotonic()
        self.log("[1/4] Нарезка: выделяю требования из документа…")
        self.emit({"t": "team", "agents": [{"key": key, "name": name} for key, name in prompts.AGENTS.items()]})
        self.emit({"t": "stage", "name": "segment"})
        self.segment()
        self.log(f"      выделено требований: {len(self.requirements)}")
        self.emit({"t": "requirements", "items": [
            {"id": r.id, "source_id": r.source_id, "summary": r.summary, "kind": r.kind,
             "a": r.line_start, "b": r.line_end}
            for r in self.requirements
        ]})
        self.emit({"t": "stage", "name": "analysis"})
        self.log("[2/4] Проверка каждого требования (ISO/IEC/IEEE 29148 п. 5.2.5) и одновременно")
        self.log("[3/4] проверка набора (ISO 29148 п. 5.2.6, IEEE 830 п. 4.3)…")
        # набору нужны только выделенные требования, поэтому он проверяется параллельно с ними
        self._evaluated.clear()
        with ThreadPoolExecutor(max_workers=1) as side:
            set_check = side.submit(self.check_set)
            try:
                self.evaluate()
            finally:
                self._evaluated.set()
            set_check.result()
        self._consolidate_style()
        self._number_findings()
        self.log("[4/4] Самопроверка замечаний и одновременно итог…")
        self.emit({"t": "stage", "name": "review"})
        self.review()
        return Result(
            doc=self.doc,
            requirements=self.requirements,
            set_criteria=self.set_criteria,
            set_findings=self.set_findings,
            placeholders=self.placeholders,
            dropped=self.dropped,
            verdict=self.verdict,
            notes=self.notes,
            seconds=time.monotonic() - started,
        )

    # --------------------------------------------------------------- 1. segment
    def segment(self) -> None:
        chunks = self._chunks()

        def ask(start: int, end: int, label: str, depth: int = 0) -> list[dict]:
            part = ""
            if label:
                part = f" Это {label} документа (строки {start}–{end})."
                above = self._headings_above(start)
                if above:
                    part += f" Заголовки выше этой части: {above}."
            try:
                # нарезка — извлечение, а не анализ: глубокое рассуждение здесь не нужно
                data = self.llm.complete_json(
                    prompts.SYSTEM,
                    prompts.segment_prompt(self.doc.numbered(start, end), part),
                    tag="segment",
                    effort="low",
                    agent="segment",
                )
            except TruncatedError:
                middle = self._split_point(start, end)
                if depth >= SEGMENT_DEPTH or middle is None:
                    raise
                self.log(f"      ответ нарезчика не уместился — делю строки {start}–{end} пополам")
                return (ask(start, middle - 1, label or "часть", depth + 1)
                        + ask(middle, end, label or "часть", depth + 1))
            items = data.get("requirements") or data.get("items") or []
            return [item for item in items if isinstance(item, dict)]

        def ask_chunk(index: int) -> list[dict]:
            start, end = chunks[index]
            label = f"часть {index + 1} из {len(chunks)}" if len(chunks) > 1 else ""
            return ask(start, end, label)

        with ThreadPoolExecutor(max_workers=min(len(chunks), self.concurrency)) as pool:
            raw = [item for items in pool.map(ask_chunk, range(len(chunks))) for item in items]

        accepted: list[Requirement] = []
        seen: set[tuple[int, str]] = set()
        rejected = 0
        for item in raw:
            quote = _text(item.get("quote"))
            hint = _int(item.get("line_start"))
            span = self.locator.find(quote, hint) if quote else None
            if span is None and hint and _int(item.get("line_end")):
                # цитата не нашлась — берём текст по строкам, если он действительно похож
                fallback = self.locator.lines_span(hint, _int(item.get("line_end")))
                if fallback and _similar(quote, fallback.text):
                    span = fallback
            if span is None:
                rejected += 1
                continue
            key = (span.line_start, normalize(span.text))
            if key in seen:
                continue
            seen.add(key)
            text = tidy(span.text)
            if not text:
                rejected += 1
                continue
            source_id = _text(item.get("source_id")) or None
            if source_id and normalize(source_id) not in normalize(
                self.doc.slice_text(span.line_start, span.line_end)
            ):
                source_id = None  # идентификатор, которого нет в этом месте документа, не принимаем
            kind = _text(item.get("kind")).lower()
            accepted.append(
                Requirement(
                    id="",
                    source_id=source_id,
                    section=_text(item.get("section")),
                    kind=kind if kind in KINDS else "other",
                    quote=text,
                    summary=_text(item.get("summary")) or _shorten(text, 90),
                    line_start=span.line_start,
                    line_end=span.line_end,
                    quote_exact=span.exact,
                    lint=lint_text(text),
                )
            )
        if rejected:
            self.notes.append(
                f"На шаге нарезки отброшено единиц, цитата которых не найдена в документе: {rejected}."
            )
        if not accepted:
            raise LLMError("Модель не выделила ни одного требования, подтверждённого текстом документа.")
        accepted.sort(key=lambda r: (r.line_start, r.line_end))
        width = max(3, len(str(len(accepted))))
        for number, requirement in enumerate(accepted, 1):
            requirement.id = f"R-{number:0{width}d}"
        self.requirements = accepted

    def _chunks(self) -> list[tuple[int, int]]:
        """Части документа для параллельной нарезки.

        Режем только на границе: по заголовкам, если их в документе достаточно, иначе ещё и после
        законченного предложения. Так требование не разрывается между частями. В PDF и DOCX
        заголовки распознаются по нумерации («4.2.3 Карты») и по строкам прописными буквами.
        """
        lines = self.doc.lines
        limit = self.segment_limit
        if len(self.doc.text) <= limit:
            return [(1, len(lines))]
        headings = {line.no for line in lines if _is_heading(line.text)}
        by_headings = len(headings) >= 3
        chunks: list[tuple[int, int]] = []
        start, size, previous = 1, 0, ""
        for line in lines:
            boundary = line.no in headings or (not by_headings and _SENTENCE_END.search(previous) is not None)
            if line.no > start and ((size > limit and boundary) or size > limit * 2):
                chunks.append((start, line.no - 1))
                start, size = line.no, 0
            size += len(line.text) + 1
            if line.text.strip():
                previous = line.text
        chunks.append((start, len(lines)))
        return chunks

    def _split_point(self, start: int, end: int) -> int | None:
        """Строка, с которой начинается вторая половина части: ближайшая к середине граница."""
        candidates = [line.no for line in self.doc.lines[start:end]       # строки start+1 … end
                      if line.text.strip() and (_is_heading(line.text) or _SENTENCE_END.search(
                          self.doc.lines[line.no - 2].text) is not None)]
        if not candidates:
            return (start + end + 1) // 2 if end - start >= 2 else None
        middle = (start + end) / 2
        return min(candidates, key=lambda no: abs(no - middle))

    def _headings_above(self, line_no: int) -> str:
        stack: list[tuple[int, str]] = []
        for line in self.doc.lines:
            if line.no >= line_no:
                break
            match = _HEADING.match(line.text)
            if match:
                level, title = len(match.group(1)), match.group(2).strip()
            elif _is_heading(line.text):
                number = re.match(r"\s*(\d+(?:\.\d+)*)", line.text)
                level, title = (number.group(1).count(".") + 1 if number else 1), line.text.strip()
            else:
                continue
            stack = [item for item in stack if item[0] < level] + [(level, title[:80])]
        return " / ".join(title for _, title in stack)

    # -------------------------------------------------------------- 2. evaluate
    def evaluate(self) -> None:
        total = len(self.requirements)
        batches = self._batches()
        done = 0
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futures = {pool.submit(self._evaluate_batch, batch): batch for batch in batches}
            for future in as_completed(futures):
                future.result()
                done += len(futures[future])
                self.log(f"      требования: проверено {done}/{total}")
        missed = [r.id for r in self.requirements if not r.evaluated]
        if missed:
            self.notes.append("Модель не вернула оценку для требований: " + ", ".join(missed) + ".")

    def _batches(self) -> list[list[Requirement]]:
        """Пакеты для проверки требований, выровненные по объёму текста.

        Время этапа определяет самый тяжёлый пакет, поэтому длинное требование идёт отдельным
        запросом, а короткие собираются вместе — не больше batch_size в пакете.
        """
        budget = BATCH_CHARS * self.batch_size / 3
        batches: list[list[Requirement]] = []
        current: list[Requirement] = []
        size = 0
        for requirement in self.requirements:
            length = len(requirement.quote)
            if current and (len(current) >= self.batch_size or size + length > budget):
                batches.append(current)
                current, size = [], 0
            current.append(requirement)
            size += length
        if current:
            batches.append(current)
        # самые тяжёлые пакеты отправляются первыми, чтобы не оказаться в хвосте
        return sorted(batches, key=lambda batch: -sum(len(r.quote) for r in batch))

    def _evaluate_batch(self, batch: list[Requirement]) -> None:
        payload = [
            {
                "id": r.id,
                "source_id": r.source_id,
                "section": r.section,
                "kind": r.kind,
                "lines": [r.line_start, r.line_end],
                "text": r.quote,
                "lint": [f"{hit['term']} — {hit['category']}" for hit in r.lint],
            }
            for r in batch
        ]
        context, note = self._context(batch)
        try:
            data = self.llm.complete_json(
                prompts.SYSTEM,
                prompts.evaluate_prompt(context, note, json.dumps(payload, ensure_ascii=False, indent=1)),
                tag="evaluate",
                agent="evaluate",
            )
        except TruncatedError:
            data = None
        except LLMError:
            if len(batch) == 1:
                raise
            data = None
        if data is None:
            if len(batch) == 1:
                return
            middle = len(batch) // 2
            self.log("      ответ не уместился — делю пакет пополам")
            self._evaluate_batch(batch[:middle])
            self._evaluate_batch(batch[middle:])
            return

        by_id = {r.id: r for r in batch}
        for item in data.get("results") or data.get("items") or []:
            if isinstance(item, dict) and _text(item.get("id")) in by_id:
                self._apply_evaluation(by_id.pop(_text(item.get("id"))), item)
        leftovers = list(by_id.values())
        if leftovers and len(leftovers) < len(batch):
            self._evaluate_batch(leftovers)

    def _apply_evaluation(self, req: Requirement, item: dict) -> None:
        verdicts = item.get("verdicts") if isinstance(item.get("verdicts"), dict) else {}
        req.verdicts = {
            code: (v if (v := _text(verdicts.get(code)).lower()) in {"ok", "fail", "na"} else "ok")
            for code in REQ_CODES
        }
        req.findings = []
        for raw in item.get("findings") or []:
            if not isinstance(raw, dict):
                continue
            criterion = _text(raw.get("criterion")).lower()
            problem = _text(raw.get("problem"))
            if criterion not in REQ_CODES or not problem:
                continue
            finding = Finding(
                scope="req",
                criterion=criterion,
                severity=_severity(raw.get("severity")),
                problem=_refs(problem),
                fix=_refs(_text(raw.get("fix"))),
                req_ids=[req.id],
            )
            span = self.locator.find(_text(raw.get("evidence")), req.line_start)
            if span and span.line_end - span.line_start <= 12:
                finding.evidence.append(Evidence(tidy(span.text), span.line_start, span.line_end, True))
            else:
                # фрагмент не найден дословно — замечание остаётся привязанным к самому требованию
                finding.evidence.append(Evidence(req.quote, req.line_start, req.line_end, False))
            req.findings.append(finding)
        failed = {f.criterion for f in req.findings}
        for code in REQ_CODES:
            if code in failed:
                req.verdicts[code] = "fail"
            elif req.verdicts[code] == "fail":
                req.verdicts[code] = "ok"  # нарушение без замечания и цитаты в отчёт не идёт
        req.findings.sort(key=lambda f: (SEVERITY_RANK[f.severity], REQ_CODES.index(f.criterion)))
        req.rewrite = _refs(_text(item.get("rewrite"))) if req.findings else ""
        req.evaluated = True
        self.emit({"t": "evaluated", "id": req.id, **{
            severity: sum(1 for f in req.findings if f.severity == severity) for severity in SEVERITIES
        }})

    def _context(self, batch: list[Requirement] | None) -> tuple[str, str]:
        if len(self.doc.text) <= FULL_CONTEXT_LIMIT or batch is None:
            if len(self.doc.text) <= FULL_CONTEXT_LIMIT * 4:
                return self.doc.numbered(), "ДОКУМЕНТ ЦЕЛИКОМ (контекст):"
            return "", "Документ слишком велик для передачи целиком — опирайся на тексты требований ниже."
        wanted: set[int] = set()
        for r in batch:
            wanted.update(range(max(1, r.line_start - 25), r.line_end + 26))
        parts, previous = [], None
        for no in sorted(wanted):
            if no > len(self.doc.lines):
                break
            if previous is not None and no != previous + 1:
                parts.append("[…]")
            piece = self.doc.numbered(no, no)
            if piece:
                parts.append(piece)
            previous = no
        return "\n".join(parts), "ФРАГМЕНТЫ ДОКУМЕНТА вокруг проверяемых требований (контекст):"

    # ------------------------------------------------------------- 3. check_set
    def check_set(self) -> None:
        requirements = [
            {
                "id": r.id,
                "source_id": r.source_id,
                "kind": r.kind,
                "lines": [r.line_start, r.line_end],
                "text": r.quote,
            }
            for r in self.requirements
        ]
        placeholders = [
            {"lines": [p["line_start"], p["line_end"]], "kind": p["kind"], "text": p["text"]}
            for p in self.placeholders
        ]
        context, note = self._context(None)
        requirements_json = json.dumps(requirements, ensure_ascii=False, indent=1)
        placeholders_json = json.dumps(placeholders, ensure_ascii=False, indent=1)

        # Агенты набора работают параллельно, у каждого своя зона. При ensemble > 1 противоречия
        # дополнительно ищет другая модель: её ответ используется, если приходит вовремя.
        jobs = [_SetJob(lens, 0) for lens in prompts.LENSES]
        jobs += [_SetJob("consistency", member) for member in range(1, self.ensemble)]

        def work(job: _SetJob) -> None:
            try:
                job.data = self.llm.complete_json(
                    prompts.SYSTEM,
                    prompts.set_prompt(job.lens, context, note, requirements_json, placeholders_json),
                    tag="set" if job.member == 0 else "second",
                    start=max(0, job.member - 1),
                    agent=job.lens,
                )
            except LLMError as exc:
                job.error = exc
            finally:
                job.done.set()
                self.emit({"t": "lens", "name": prompts.AGENTS[job.lens], "ok": job.error is None,
                           "findings": len((job.data or {}).get("findings") or [])})

        for job in jobs:
            threading.Thread(target=work, args=(job,), daemon=True).start()
        primary = [job for job in jobs if job.member == 0]
        extra = [job for job in jobs if job.member > 0]
        for job in primary:
            job.done.wait()
        failed = [job for job in primary if job.error]
        if len(failed) == len(primary):
            raise failed[0].error
        for job in failed:
            title = prompts.LENSES[job.lens]["title"]
            self.notes.append(f"Агент «{prompts.AGENTS[job.lens]}» ({title}) не ответил: {job.error}")
        if extra:
            self._evaluated.wait()            # пока проверяются требования, ждать второе мнение бесплатно
            deadline = time.monotonic() + self.ensemble_wait
            for job in extra:
                if not job.done.wait(max(0.0, deadline - time.monotonic())):
                    self.notes.append(
                        "Вторая модель ансамбля не успела ответить на поиск противоречий за отведённое "
                        f"время ({self.ensemble_wait:.0f} с после остальных шагов); её ответ не использован."
                    )
                elif job.error:
                    self.notes.append(f"Вторая модель ансамбля не ответила на поиск противоречий: {job.error}")
        answers = [job.data for job in jobs if job.done.is_set() and job.data]
        self.log(f"      набор: получено ответов — {len(answers)} из {len(jobs)}")

        findings: list[Finding] = []
        unverified = 0
        verdicts: dict[str, dict] = {}
        rank = {"ok": 0, "partial": 1, "fail": 2}
        for data in answers:
            found, lost = self._parse_set_findings(data)
            unverified += lost
            for finding in found:
                twin = next((f for f in findings if _same_place(f, finding)), None)
                if twin is None:
                    findings.append(finding)
                elif len(finding.problem) > len(twin.problem):
                    findings[findings.index(twin)] = finding
            for raw in data.get("criteria") or []:
                if not isinstance(raw, dict):
                    continue
                code = _text(raw.get("criterion")).lower()
                status = _text(raw.get("status")).lower()
                if code not in SET_CODES or status not in rank:
                    continue
                old = verdicts.get(code)
                if old is None or rank[status] > rank[old["status"]] or (
                    status == old["status"] and len(_text(raw.get("rationale"))) > len(old["rationale"])
                ):
                    verdicts[code] = {"status": status, "rationale": _refs(_text(raw.get("rationale")))}
        if unverified:
            self.notes.append(
                f"Отклонено замечаний набора без подтверждённой привязки к тексту: {unverified}."
            )
        findings.sort(key=lambda f: (SEVERITY_RANK[f.severity], SET_CODES.index(f.criterion)))
        self.set_findings = findings

        self.set_criteria = []
        for code in SET_CODES:
            row = verdicts.get(code, {"status": "", "rationale": ""})
            status = row["status"]
            has_findings = any(f.criterion == code for f in findings)
            if not status:
                status = "fail" if has_findings else "ok"
            if status == "ok" and has_findings:
                status = "partial"
            self.set_criteria.append({"criterion": code, "status": status, "rationale": row["rationale"]})

    def _parse_set_findings(self, data: dict) -> tuple[list[Finding], int]:
        known = {r.id for r in self.requirements}
        findings: list[Finding] = []
        unverified = 0
        for raw in data.get("findings") or []:
            if not isinstance(raw, dict) or not _text(raw.get("problem")):
                continue
            criterion = _text(raw.get("criterion")).lower()
            if criterion not in SET_CODES:
                criterion = "set_" + criterion if "set_" + criterion in SET_CODES else "set_consistent"
            kind = _text(raw.get("type")).lower()
            finding = Finding(
                scope="set",
                criterion=criterion,
                severity=_severity(raw.get("severity")),
                problem=_refs(_text(raw.get("problem"))),
                fix=_refs(_text(raw.get("fix"))),
                type=kind if kind in SET_FINDING_TYPES else "other",
                req_ids=[i for i in _ids(raw.get("requirement_ids")) if i in known],
            )
            for ev in raw.get("evidence") or []:
                if isinstance(ev, str):
                    ev = {"quote": ev}
                if not isinstance(ev, dict):
                    continue
                span = self.locator.find(_text(ev.get("quote")), _int(ev.get("line")))
                if span and span.line_end - span.line_start <= 12:
                    finding.evidence.append(Evidence(tidy(span.text), span.line_start, span.line_end, True))
            if not finding.evidence and not finding.req_ids:
                unverified += 1
                finding.note = "ни одна цитата не найдена в документе"
                if not any(d.problem == finding.problem for d in self.dropped):
                    self.dropped.append(finding)
                continue
            # требования, в строки которых попали цитаты, тоже считаем затронутыми
            for ev in finding.evidence:
                for r in self.requirements:
                    if r.line_start <= ev.line_start <= r.line_end and r.id not in finding.req_ids:
                        if normalize(ev.quote) in normalize(r.quote):
                            finding.req_ids.append(r.id)
            finding.req_ids.sort()
            findings.append(finding)
        return findings, unverified

    # ------------------------------------------------- системные замечания стиля
    def _consolidate_style(self) -> None:
        """Системный дефект оформления — одно замечание набора, посчитанное кодом.

        Если у значительной части требований нет идентификатора или модальности «должен»,
        это один дефект документа, а не десятки одинаковых нарушений. Агент считает такие
        требования сам, а совпадающие по смыслу замечания модели убирает из карточек.
        """
        total = len(self.requirements)
        no_id = [r for r in self.requirements if not r.source_id]
        textual = [r for r in self.requirements if r.kind != "acceptance" and not _NOT_PROSE.search(r.quote)]
        no_modal = [r for r in textual if not _MODAL.search(r.quote)]
        hits = [
            (r, f)
            for r in self.requirements
            for f in r.findings
            if f.criterion == "conforming" and f.severity == "minor" and _STYLE.search(f.problem)
        ]
        threshold = max(3, round(total * 0.3))
        if len(no_id) < threshold and len({r.id for r, _ in hits}) < threshold + 1:
            return
        affected = {r.id: r for r in no_id + no_modal + [r for r, _ in hits]}
        finding = Finding(
            scope="set",
            criterion="set_traceable",
            severity="major",
            type="structure",
            req_ids=sorted(affected),
            evidence=[Evidence(r.quote, r.line_start, r.line_end, True) for r in (no_id or list(affected.values()))[:3]],
            problem=(
                f"Системный дефект оформления (подсчитан агентом по тексту документа). Собственного "
                f"идентификатора нет у {len(no_id)} из {total} требований"
                + (f" ({id_ranges([r.id for r in no_id])})" if no_id else "")
                + f"; явной модальности («должен», «может», «запрещено») нет у {len(no_modal)} из "
                f"{len(textual)} требований, записанных текстом. На требование без идентификатора нельзя "
                f"сослаться из тестов, задач и замечаний, а без модальности неясно, обязательное это "
                f"поведение или описание. Замечание вынесено на уровень набора, чтобы не повторять его "
                f"в каждой карточке."
            ),
            fix=(
                "Присвоить каждому требованию уникальный идентификатор и записать требования единым "
                "шаблоном: «<субъект> должен <действие> <объект> <условие, значение с единицами>»."
            ),
        )
        for r, f in hits:
            r.findings.remove(f)
            if not r.findings:
                r.rewrite = ""
        for r in affected.values():
            r.systemic["conforming"] = ""             # ID подставляется после нумерации
            if r.verdicts:
                r.verdicts["conforming"] = "fail"
        self._style_finding = finding
        self.set_findings.append(finding)
        self.set_findings.sort(key=lambda f: (SEVERITY_RANK[f.severity], SET_CODES.index(f.criterion)))
        for row in self.set_criteria:
            if row["criterion"] == "set_traceable" and row["status"] == "ok":
                row["status"] = "partial"

    # ---------------------------------------------------------------- 4. review
    def _number_findings(self) -> None:
        ordered = [f for r in self.requirements for f in r.findings] + self.set_findings
        width = max(3, len(str(len(ordered))))
        for number, finding in enumerate(ordered, 1):
            finding.id = f"F-{number:0{width}d}"
        style = getattr(self, "_style_finding", None)
        for r in self.requirements:
            if "conforming" in r.systemic:
                r.systemic["conforming"] = style.id if style else ""

    def review(self) -> None:
        """Самопроверка замечаний (частями, параллельно) и итог (сильная модель) — одновременно."""
        active = [f for r in self.requirements for f in r.findings] + self.set_findings
        data: dict = {"drop": [], "severity": []}
        verdict_raw: dict = {}
        challenge: list[dict] = []
        if self.review_enabled and active:
            def brief(f: Finding) -> dict:
                return {
                    "id": f.id,
                    "scope": "набор" if f.scope == "set" else "требование",
                    "requirements": id_ranges(f.req_ids) if len(f.req_ids) > 12 else f.req_ids,
                    "criterion": BY_CODE[f.criterion].name,
                    "severity": f.severity,
                    "evidence": [e.quote for e in f.evidence if e.verified],
                    "problem": f.problem,
                }

            def audit(part: tuple[list[Requirement], list[Finding]]) -> dict:
                requirements, findings = part
                listed = [
                    {"id": r.id, "source_id": r.source_id, "lines": [r.line_start, r.line_end], "text": r.quote}
                    for r in requirements
                ]
                try:
                    return self.llm.complete_json(
                        prompts.SYSTEM,
                        prompts.audit_prompt(
                            json.dumps(listed, ensure_ascii=False, indent=1),
                            json.dumps([brief(f) for f in findings], ensure_ascii=False, indent=1),
                        ),
                        tag="audit",
                        effort="low",     # сверка замечаний с цитатами, глубокое рассуждение не нужно
                        agent="audit",
                    )
                except LLMError as exc:
                    self.notes.append(f"Часть самопроверки не выполнена ({exc}); замечания оставлены как есть.")
                    return {}

            def verdict() -> dict:
                key = [f for f in active if f.severity == "critical"]
                key += [f for f in self.set_findings if f.severity == "major"]
                if len(key) < 8:
                    key += [f for f in active if f.severity == "major" and f not in key]
                summary = {
                    "document": self.doc.title,
                    "requirements": len(self.requirements),
                    "requirements_with_findings": sum(1 for r in self.requirements if r.findings),
                    "findings": {s: sum(1 for f in active if f.severity == s) for s in SEVERITIES},
                    "set_criteria": {BY_CODE[row["criterion"]].name: row["status"] for row in self.set_criteria},
                    "unfilled_places": len(self.placeholders),
                }
                try:
                    return self.llm.complete_json(
                        prompts.SYSTEM,
                        prompts.verdict_prompt(
                            json.dumps(summary, ensure_ascii=False, indent=1),
                            json.dumps([brief(f) for f in key[:70]], ensure_ascii=False, indent=1),
                        ),
                        tag="verdict",
                        agent="verdict",
                    )
                except LLMError as exc:
                    self.notes.append(f"Модель не сформулировала итог ({exc}); итог построен по правилам агента.")
                    return {}

            # Самопроверка — улучшение, а не обязательный шаг: части, не ответившие за self.review_wait,
            # пропускаются, чтобы зависший запрос не задерживал отчёт.
            parts = self._audit_parts(self.audit_size)
            answers: list[dict | None] = [None] * len(parts)
            done = [threading.Event() for _ in parts]

            def run_audit(index: int) -> None:
                try:
                    answers[index] = audit(parts[index])
                finally:
                    done[index].set()

            # Оппонент — другая модель — перепроверяет критичные замечания по тексту документа.
            # Замечания делятся на небольшие пачки, которые проверяются одновременно: вторая модель
            # обычно медленнее основной, а пачка успевает в отведённое время.
            criticals = [f for f in active if f.severity == "critical"]
            if not getattr(self.llm, "independent_review", True):
                # та же модель, что вела анализ, не может быть независимым оппонентом
                criticals = []
                self.notes.append(
                    "Оппонент не запускался: в пуле одна модель, независимая перепроверка невозможна."
                )
            packs = [criticals[i:i + self.challenge_pack] for i in range(0, len(criticals), self.challenge_pack)]
            challenged = [threading.Event() for _ in packs]
            pack_answers: list[list[dict]] = [[] for _ in packs]
            context, note = self._context(None)

            def run_challenge(index: int) -> None:
                info: dict = {}
                try:
                    answer = self.llm.complete_json(
                        prompts.SYSTEM,
                        prompts.challenge_prompt(
                            context, note, json.dumps([brief(f) for f in packs[index]], ensure_ascii=False, indent=1)
                        ),
                        tag="challenge",
                        agent="challenge",
                        effort="low",     # сверка готового утверждения с текстом; так вторая модель успевает в срок
                        info=info,
                    )
                    pack_answers[index] = [
                        {**item, "model": info.get("model", "")}
                        for item in answer.get("results") or answer.get("items") or []
                        if isinstance(item, dict)
                    ]
                except LLMError as exc:
                    self.notes.append(f"Оппонент не ответил по части критичных замечаний ({exc}).")
                finally:
                    challenged[index].set()

            started = time.monotonic()
            for index in range(len(packs)):
                threading.Thread(target=run_challenge, args=(index,), daemon=True).start()
            for index in range(len(parts)):
                threading.Thread(target=run_audit, args=(index,), daemon=True).start()
            answer = verdict()
            # модель может положить priorities рядом с verdict, а не внутрь — принимаем оба варианта
            inner = answer.get("verdict") if isinstance(answer.get("verdict"), dict) else {}
            verdict_raw = {**{k: v for k, v in answer.items() if k != "verdict"}, **inner}
            late = 0
            for index, event in enumerate(done):
                if not event.wait(max(0.0, started + self.review_wait - time.monotonic())):
                    late += 1
                    continue
                part = answers[index] or {}
                data["drop"] += [x for x in part.get("drop") or [] if isinstance(x, dict)]
                data["severity"] += [x for x in part.get("severity") or [] if isinstance(x, dict)]
            if late:
                self.notes.append(
                    f"Самопроверка: {late} из {len(parts)} частей не ответили за {self.review_wait:.0f} с — "
                    f"их замечания оставлены без изменений."
                )
            missed = 0
            for index, event in enumerate(challenged):
                # учитываются только пачки, ответившие до срока; опоздавшие ответы не читаются вовсе
                if event.wait(max(0.0, started + self.review_wait - time.monotonic())):
                    challenge += pack_answers[index]
                else:
                    missed += len(packs[index])
            if missed:
                self.notes.append(
                    f"Оппонент не успел перепроверить {missed} из {len(criticals)} критичных замечаний "
                    f"за {self.review_wait:.0f} с; они оставлены без перепроверки."
                )

        # замечания, на которые опирается итог, самопроверка не отклоняет
        cited = set(re.findall(r"F-\d+", json.dumps(verdict_raw, ensure_ascii=False)))
        data["drop"] = [x for x in data["drop"] if _text(x.get("id")) not in cited]

        by_id = {f.id: f for f in active}
        for change in data.get("severity") or []:
            if isinstance(change, dict) and _text(change.get("id")) in by_id:
                severity = _text(change.get("severity")).lower()
                if severity in SEVERITIES:
                    by_id[_text(change.get("id"))].severity = severity
        # Решения оппонента. Оспоренное замечание не удаляется, а получает пометку и теряет статус
        # критичного — но только при двух условиях: итог на него не опирается и оппонент не оспорил
        # больше половины критичных замечаний разом (такой ответ считается ненадёжным целиком).
        decisions = []
        for item in challenge:
            status = _text(item.get("status")).lower()
            if _text(item.get("id")) in by_id and status in {"confirmed", "downgraded", "disputed"}:
                decisions.append((by_id[_text(item.get("id"))], status, item))
        objections = sum(1 for _, status, _ in decisions if status != "confirmed")
        trusted = not (len(decisions) >= 4 and objections > len(decisions) / 2)
        if not trusted:
            self.notes.append(
                f"Оппонент оспорил {objections} из {len(decisions)} критичных замечаний — больше половины; "
                f"критичность оставлена без изменений, возражения приведены в карточках."
            )
        for finding, status, item in decisions:
            lowered = status != "confirmed" and trusted and finding.id not in cited and finding.severity == "critical"
            finding.challenge = {
                "model": _text(item.get("model")),
                "status": status,
                "reason": _refs(_text(item.get("reason"))),
                "lowered": lowered,
            }
            if lowered:
                finding.severity = "major"
        drop = {}
        for item in data.get("drop") or []:
            if isinstance(item, dict) and _text(item.get("id")) in by_id:
                drop[_text(item.get("id"))] = _text(item.get("reason")) or "отклонено рецензентом"
        if len(drop) > len(active) * 0.6:
            self.notes.append("Самопроверка предложила отклонить более 60 % замечаний — отклонения не применены.")
            drop = {}
        for finding_id, reason in drop.items():
            finding = by_id[finding_id]
            finding.note = reason
            self.dropped.append(finding)
        style = getattr(self, "_style_finding", None)
        if style is not None and style.id in drop:
            drop.pop(style.id)                # сводное замечание построено кодом, а не моделью
            self.dropped = [f for f in self.dropped if f is not style]
        if drop:
            self.set_findings = [f for f in self.set_findings if f.id not in drop]
            for r in self.requirements:
                if any(f.id in drop for f in r.findings):
                    r.findings = [f for f in r.findings if f.id not in drop]
                    failed = {f.criterion for f in r.findings} | set(r.systemic)
                    for code in REQ_CODES:
                        if r.verdicts.get(code) == "fail" and code not in failed:
                            r.verdicts[code] = "ok"
                    if not r.findings:
                        r.rewrite = ""
            for row in self.set_criteria:
                if row["status"] != "ok" and not row["rationale"] and not any(
                    f.criterion == row["criterion"] for f in self.set_findings
                ):
                    row["status"] = "ok"
        self.verdict = self._verdict(verdict_raw)

    def _audit_parts(self, size: int) -> list[tuple[list[Requirement], list[Finding]]]:
        """Части для самопроверки.

        Самопроверяются замечания набора: их дают несколько независимых агентов, и там возможны
        дубликаты. Замечания упорядочены по месту в документе, поэтому повторы об одном и том же
        месте попадают в одну часть. Замечания к отдельным требованиям уже прошли привязку к тексту.
        """
        def where(f: Finding) -> int:
            return min((e.line_start for e in f.evidence if e.line_start), default=10 ** 9)

        ordered = sorted(self.set_findings, key=lambda f: (where(f), f.id))
        parts = []
        for offset in range(0, len(ordered), size):
            chunk = ordered[offset:offset + size]
            touched = {i for f in chunk for i in f.req_ids}
            parts.append(([r for r in self.requirements if r.id in touched], chunk))
        return parts

    def _verdict(self, raw: dict) -> dict:
        remaining = [f for r in self.requirements for f in r.findings] + self.set_findings
        known = {f.id: f for f in remaining}
        critical = [f for f in remaining if f.severity == "critical"]
        major = [f for f in remaining if f.severity == "major"]
        rule = "no" if critical else ("conditional" if major else "yes")
        order = {"no": 0, "conditional": 1, "yes": 2}

        def decide(key: str) -> tuple[str, bool]:
            value = _text(raw.get(key)).lower()
            if value not in order:
                return rule, False
            # модель не может объявить документ готовым при оставшихся критичных дефектах
            if critical and value == "yes":
                return "conditional", True
            return value, False

        development, dev_adjusted = decide("development")
        testing, test_adjusted = decide("testing")
        priorities = []
        for item in raw.get("priorities") or []:
            if not isinstance(item, dict) or not _text(item.get("title")):
                continue
            ids = [i for i in _ids(item.get("finding_ids")) if i in known]
            priorities.append({
                "title": _refs(_text(item.get("title"))),
                "action": _refs(_text(item.get("action"))),
                "finding_ids": ids,
            })
        if not priorities:
            for finding in sorted(remaining, key=lambda f: SEVERITY_RANK[f.severity])[:7]:
                priorities.append({
                    "title": f"{BY_CODE[finding.criterion].name}: {', '.join(finding.req_ids) or 'документ'}",
                    "action": finding.fix or finding.problem,
                    "finding_ids": [finding.id],
                })
        return {
            "development": development,
            "testing": testing,
            "rationale": _refs(_text(raw.get("rationale"))),
            "priorities": priorities[:7],
            "adjusted": dev_adjusted or test_adjusted,
            "by_model": bool(raw),
        }


# ------------------------------------------------------------------- helpers
_HEADING = re.compile(r"\s{0,3}(#{1,6})\s+(.*)")
_NUMBERED = re.compile(r"\s*(?:раздел\s+)?\d{1,2}(?:\.\d{1,2}){0,3}\.?\s+[А-ЯЁA-Z]", re.I)
_SENTENCE_END = re.compile(r"[.;:!?»)]\s*$")


def _is_heading(text: str) -> bool:
    """Заголовок раздела: разметка Markdown, нумерация «4.2.3 Название» или короткая строка прописными."""
    stripped = text.strip()
    if not stripped or len(stripped) > 100:
        return False
    if _HEADING.match(text):
        return True
    if _NUMBERED.match(text) and not stripped.endswith((";", ",")):
        return True
    letters = [ch for ch in stripped if ch.isalpha()]
    return len(letters) >= 4 and sum(ch.isupper() for ch in letters) / len(letters) > 0.85
_STYLE = re.compile(r"идентификатор|модальн|долж(?:ен|на|но|ны)\b|shall", re.I)
_MODAL = re.compile(r"долж|обязан|необходимо|следует|запрещ|не допуска|\bмо(?:жет|гут)\b|shall|must|should", re.I)
_NOT_PROSE = re.compile(r"[|{}]|→")   # строки таблиц, примеры JSON и схемы стрелками — не текстовые требования


def id_ranges(ids: list[str]) -> str:
    """«R-001, R-002, R-003, R-007» → «R-001–R-003, R-007»."""
    parsed = sorted((int(i.split("-")[1]), i) for i in ids if re.fullmatch(r"[A-Z]-\d+", i))
    out, start, prev = [], None, None
    for number, label in parsed:
        if prev is not None and number == prev[0] + 1:
            prev = (number, label)
            continue
        if start is not None:
            out.append(start[1] if start == prev else f"{start[1]}–{prev[1]}")
        start = prev = (number, label)
    if start is not None:
        out.append(start[1] if start == prev else f"{start[1]}–{prev[1]}")
    return ", ".join(out)
_LINE_REF = re.compile(r"(?:\b(в|на|из|со?|к|по|от|у)\s+)?\bL0*(\d{1,5})\b(?!\|)", re.I)
_CASES = {"в": "строке", "на": "строке", "к": "строке", "по": "строке", "из": "строки", "от": "строки",
          "у": "строки", "с": "строкой", "со": "строкой"}


def _refs(text: str) -> str:
    """Служебные ссылки модели вида «L064» превращает в «строка 64» для читателя отчёта."""
    def swap(match: re.Match) -> str:
        preposition, number = match.group(1), int(match.group(2))
        if preposition:
            return f"{preposition} {_CASES[preposition.lower()]} {number}"
        return f"строка {number}"
    text = re.sub(r"(строк\w*\s+)L0*(\d{1,5})\b", r"\1\2", text or "", flags=re.I)   # «в строке L12» → «в строке 12»
    return _LINE_REF.sub(swap, text)


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = " ".join(str(v) for v in value)
    return " ".join(str(value).split()) if not isinstance(value, str) else value.strip()


def _int(value) -> int | None:
    try:
        return int(str(value).strip().lstrip("Ll"))
    except (TypeError, ValueError):
        return None


def _ids(value) -> list[str]:
    if isinstance(value, str):
        value = re.findall(r"[RF]-\d+", value)
    if not isinstance(value, list):
        return []
    out = []
    for item in value:
        item = _text(item)
        if item and item not in out:
            out.append(item)
    return out


def _severity(value) -> str:
    value = _text(value).lower()
    return value if value in SEVERITIES else "major"


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _same_place(a: Finding, b: Finding) -> bool:
    """Два замечания набора от разных моделей об одном и том же: те же требования и те же строки."""
    lines_a = {(e.line_start, e.line_end) for e in a.evidence}
    lines_b = {(e.line_start, e.line_end) for e in b.evidence}
    return bool(lines_a) and lines_a == lines_b and a.req_ids == b.req_ids


def _similar(quote: str, text: str) -> bool:
    a = set(re.findall(r"\w{3,}", normalize(quote)))
    b = set(re.findall(r"\w{3,}", normalize(text)))
    return bool(a) and len(a & b) / len(a) >= 0.6
