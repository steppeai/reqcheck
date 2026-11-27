"""Сборка отчёта в Markdown.

Отчёт строится детерминированно из структурированного результата конвейера: модель
поставляет содержание замечаний, а структуру, подсчёты и ссылки на строки формирует код.
"""

from __future__ import annotations

import re
from collections import Counter

from .criteria import (
    BY_CODE,
    KINDS,
    REQUIREMENT_CRITERIA,
    SET_CRITERIA,
    SET_FINDING_TYPES,
    SEVERITIES,
    SEVERITY_LABEL,
)
from .pipeline import Finding, Requirement, Result, id_ranges

MARK = {"ok": "✓", "fail": "✗", "na": "–", "partial": "±"}
SET_STATUS = {"ok": "✓ выполнен", "partial": "± частично", "fail": "✗ нарушен"}
READY = {"yes": "**Да**", "conditional": "**Условно**", "no": "**Нет**"}
READY_WORD = {"yes": "можно", "conditional": "можно частично", "no": "нельзя"}
CRITICAL_GROUPS = [
    ("Непроверяемые формулировки", {"verifiable", "set_verifiable", "set_validatable"}),
    ("Противоречивые формулировки", {"set_consistent", "correct", "set_correct"}),
    ("Неполные формулировки", {"complete", "set_complete"}),
    ("Неоднозначные формулировки", {"unambiguous", "set_comprehensible"}),
]


def render(result: Result, passport: dict) -> str:
    doc = result.doc
    reqs = result.requirements
    findings = result.findings
    out: list[str] = []
    add = out.append

    add("# Отчёт о проверке требований")
    add("")
    add(f"**Документ:** «{doc.title}»  ")
    add("Отчёт сформирован автоматически агентом `reqcheck`; текст замечаний получен от модели, "
        "привязка к строкам документа и подсчёты выполнены кодом агента.")
    add("")

    # --------------------------------------------------------------- коротко
    lead = Counter(f.severity for f in findings)
    add("## Коротко")
    add("")
    add(f"- **Начинать разработку:** {READY_WORD[result.verdict['development']]}. "
        f"**Начинать тестирование:** {READY_WORD[result.verdict['testing']]}.")
    add(f"- Выделено требований: {len(reqs)}; нарушений: {len(findings)} — критичных {lead.get('critical', 0)}, "
        f"существенных {lead.get('major', 0)}, незначительных {lead.get('minor', 0)}.")
    if result.verdict["priorities"]:
        add("- Исправить в первую очередь:")
        for number, item in enumerate(result.verdict["priorities"], 1):
            refs = f" ({', '.join(item['finding_ids'][:6])})" if item["finding_ids"] else ""
            add(f"  {number}. {item['title']}{refs}")
    add("")
    add("Обоснование итога — в разделе 6, список критичных дефектов — в разделе 5, каждое замечание "
        "с цитатой и номером строки — в разделах 3 и 4.")
    add("")

    # ------------------------------------------------------------ 1. паспорт
    add("## 1. Паспорт прогона")
    add("")
    add("| Параметр | Значение |")
    add("| :--- | :--- |")
    rows = [
        ("Название документа", doc.title),
        ("Файл", f"`{doc.path.name}` — {_format(doc.fmt)}, " + f"{doc.size:,}".replace(",", " ") + " байт"
         + (f", страниц: {doc.pages}" if doc.pages else "") + f", строк: {len(doc.lines)}"),
        ("SHA-256 файла", f"`{doc.sha256}`"),
        ("Дата прогона", passport["date"]),
        ("Модель", passport["model"]),
        ("Настройка пула моделей", passport.get("chain", "—")),
        ("Версия агента", passport["version"]),
        ("Критерии", "ISO/IEC/IEEE 29148:2018 — п. 5.2.5 (требование), п. 5.2.6 (набор), п. 5.2.7 (язык); "
                     "IEEE Std 830-1998 — п. 4.3"),
        ("Обращения к модели", passport["calls"]),
        ("Длительность", _duration(result.seconds)),
        ("Команда запуска", f"`{passport['command']}`"),
    ]
    for name, value in rows:
        add(f"| {name} | {_cell(value)} |")
    add("")

    # ------------------------------------------------------------- 2. нарезка
    numbered = sum(1 for r in reqs if r.source_id)
    add("## 2. Как агент нарезал требования")
    add("")
    add(f"Выделено единиц проверки: **{len(reqs)}**; из них с идентификатором из документа — {numbered}, "
        f"без идентификатора — {len(reqs) - numbered} (им агент присвоил собственные номера `R-…`).")
    add("")
    add("Правило нарезки: пункт с собственным идентификатором в документе — одна единица целиком; "
        "текст без идентификатора делится на законченные утверждения (предложение, пункт списка, строка "
        "таблицы). Реквизиты, заголовки и незаполненные шаблоны единицами не считаются — они оцениваются "
        "в разделе 4. Цитата каждой единицы сверена с текстом документа и приведена полностью в разделе 3.")
    add("")
    add("| ID в отчёте | ID в документе | Место | Краткая формулировка | Цитата (начало) |")
    add("| :--- | :--- | :--- | :--- | :--- |")
    for r in reqs:
        add(f"| {r.id} | {_cell(r.source_id) if r.source_id else '— (нет)'} | {_where(result, r.line_start, r.line_end)} "
            f"| {_cell(r.summary)} | {_cell(_shorten(_show(r.quote), 70))} |")
    add("")

    # ------------------------------------------------- 3. каждое требование
    add("## 3. Проверка каждого требования")
    add("")
    add("Критерии — характеристики отдельного требования по ISO/IEC/IEEE 29148:2018, п. 5.2.5. "
        "Обозначения: ✓ — выполнен, ✗ — нарушен, – — неприменим, ? — модель не вернула оценку.")
    add("")
    add("### 3.1. Матрица результатов")
    add("")
    add("| Требование | " + " | ".join(c.short for c in REQUIREMENT_CRITERIA) + " | Замечаний |")
    add("| :--- | " + " | ".join(":---:" for _ in REQUIREMENT_CRITERIA) + " | :---: |")
    for r in reqs:
        label = f"{r.id}" + (f" ({_cell(r.source_id)})" if r.source_id else "")
        marks = [MARK.get(r.verdicts.get(c.code, ""), "?") if r.evaluated else "?" for c in REQUIREMENT_CRITERIA]
        add(f"| {label} | " + " | ".join(marks) + f" | {len(r.findings)} |")
    if any(r.systemic for r in reqs):
        add("")
        add("Столбец «Замечаний» считает замечания к самому требованию. Нарушение, общее для большинства "
            "требований (✗ в столбце «Соотв.» без отдельного замечания), оформлено одним замечанием набора "
            "в разделе 4.2.")
    add("")
    add("Расшифровка столбцов: " + "; ".join(f"{c.short} — {c.name}" for c in REQUIREMENT_CRITERIA) + ".")
    add("")
    add("### 3.2. Карточки требований")
    add("")
    for r in reqs:
        _requirement_card(add, result, r)

    # ------------------------------------------------------------ 4. набор
    add("## 4. Проверка всего набора требований")
    add("")
    add("### 4.1. Характеристики набора")
    add("")
    add("| Критерий | Источник | Результат | Обоснование |")
    add("| :--- | :--- | :--- | :--- |")
    status_by_code = {row["criterion"]: row for row in result.set_criteria}
    for c in SET_CRITERIA:
        row = status_by_code.get(c.code, {"status": "ok", "rationale": ""})
        related = [f.id for f in result.set_findings if f.criterion == c.code]
        rationale = row["rationale"] or ("Нарушений не выявлено." if row["status"] == "ok" else "")
        if related:
            rationale = (rationale + " " if rationale else "") + "Замечания: " + ", ".join(related) + "."
        add(f"| {c.name} | {c.source} | {SET_STATUS.get(row['status'], row['status'])} | {_cell(rationale)} |")
    add("")
    add("### 4.2. Дефекты набора")
    add("")
    if not result.set_findings:
        add("Дефектов уровня набора не выявлено.")
        add("")
    for f in result.set_findings:
        _finding_block(add, result, f, heading=True)

    add("### 4.3. Незаполненные места документа")
    add("")
    if result.placeholders:
        add("Найдены автоматически, без участия модели (поиск прочерков, пустых строк таблиц, "
            "непроставленных отметок и слов-заглушек).")
        add("")
        add("| Место | Вид | Текст в документе |")
        add("| :--- | :--- | :--- |")
        for p in result.placeholders:
            count = f" (строк: {p['count']})" if p["count"] > 1 else ""
            add(f"| {_where(result, p['line_start'], p['line_end'])} | {p['kind']}{count} "
                f"| {_cell(_shorten(p['text'], 140))} |")
    else:
        add("Незаполненных мест автоматическим поиском не найдено.")
    add("")

    # ------------------------------------------------------------ 5. сводка
    severities = Counter(f.severity for f in findings)
    with_defects = sum(1 for r in reqs if r.findings)
    add("## 5. Сводка")
    add("")
    add("| Показатель | Значение |")
    add("| :--- | :--- |")
    add(f"| Требований выделено | {len(reqs)} |")
    add(f"| Требований с нарушениями | {with_defects} |")
    add(f"| Требований без нарушений | {len(reqs) - with_defects} |")
    add(f"| Нарушений всего | {len(findings)} |")
    add(f"| — в отдельных требованиях | {len(findings) - len(result.set_findings)} |")
    add(f"| — на уровне набора | {len(result.set_findings)} |")
    for severity in SEVERITIES:
        add(f"| Нарушений уровня «{SEVERITY_LABEL[severity]}» | {severities.get(severity, 0)} |")
    add(f"| Незаполненных мест документа | {len(result.placeholders)} |")
    add("")
    if findings:
        add("**Нарушения по критериям**")
        add("")
        add("| Критерий | Всего | Критичных | Существенных | Незначительных |")
        add("| :--- | :---: | :---: | :---: | :---: |")
        for c in REQUIREMENT_CRITERIA + SET_CRITERIA:
            group = [f for f in findings if f.criterion == c.code]
            if group:
                per = Counter(f.severity for f in group)
                add(f"| {c.name} | {len(group)} | {per.get('critical', 0)} | {per.get('major', 0)} "
                    f"| {per.get('minor', 0)} |")
        add("")
    checked = [f for f in findings if f.challenge]
    if checked:
        by_status = Counter(f.challenge["status"] for f in checked)
        add(f"Критичные замечания перепроверены оппонентом — другой моделью: всего {len(checked)}, "
            f"подтверждено {by_status.get('confirmed', 0)}, критичность признана завышенной у "
            f"{by_status.get('downgraded', 0)}, оспорено {by_status.get('disputed', 0)}. Такие замечания остаются "
            f"в отчёте с обоснованием оппонента; критичность снижена у "
            f"{sum(1 for f in checked if f.challenge.get('lowered'))} из них.")
        add("")
    add("### Критичные дефекты")
    add("")
    critical = [f for f in findings if f.severity == "critical"]
    if not critical:
        add("Критичных дефектов не выявлено.")
        add("")
    else:
        # Противоречие между требованиями видно дважды: в карточке требования (корректность) и в
        # проверке набора. В списке оно показывается один раз — замечанием набора со ссылками на карточки.
        echoes: dict[str, list[str]] = {}
        for f in critical:
            if f.scope != "req" or f.criterion != "correct":
                continue
            parent = next((s for s in result.set_findings
                           if s.type == "contradiction" and s.severity == "critical" and f.req_ids[0] in s.req_ids),
                          None)
            if parent is not None:
                echoes.setdefault(parent.id, []).append(f.id)
        folded = {i for ids in echoes.values() for i in ids}
        listed: set[str] = set(folded)
        groups = CRITICAL_GROUPS + [("Прочие критичные дефекты", set(BY_CODE))]
        for title, codes in groups:
            group = [f for f in critical if f.criterion in codes and f.id not in listed]
            if not group:
                continue
            listed.update(f.id for f in group)
            add(f"**{title}**")
            add("")
            for f in sorted(group, key=lambda f: f.scope != "set"):
                target = (id_ranges(f.req_ids) if len(f.req_ids) > 12 else
                          ", ".join(_req_label(result, i) for i in f.req_ids)) or "документ в целом"
                place = _evidence_place(result, f)
                same = f" _(то же в карточках требований: {', '.join(echoes[f.id])})_" if f.id in echoes else ""
                add(f"- **{f.id}** · {target} · {place} — {_first_sentence(f.problem)}{same}")
            add("")
        if folded:
            add(f"Критичных замечаний всего {len(critical)}; {len(folded)} из них повторяют в карточках "
                f"требований противоречия, показанные выше замечаниями набора.")
            add("")

    # -------------------------------------------------------------- 6. итог
    verdict = result.verdict
    add("## 6. Итог")
    add("")
    add("| Вопрос | Ответ |")
    add("| :--- | :--- |")
    add(f"| Можно ли по этому документу начинать разработку | {READY[verdict['development']]} |")
    add(f"| Можно ли по этому документу начинать тестирование | {READY[verdict['testing']]} |")
    add("")
    if verdict.get("rationale"):
        add(f"**Обоснование.** {verdict['rationale']}")
        add("")
    if verdict.get("adjusted"):
        add("_Ответ модели «да» скорректирован агентом до «условно»: в отчёте остались критичные дефекты._")
        add("")
    if not verdict.get("by_model"):
        add("_Итог построен по правилу агента: есть критичные дефекты — «нет»; есть только существенные — "
            "«условно»; иначе — «да»._")
        add("")
    add("### Что исправить в первую очередь")
    add("")
    if verdict["priorities"]:
        for number, item in enumerate(verdict["priorities"], 1):
            refs = f" _(замечания: {', '.join(item['finding_ids'])})_" if item["finding_ids"] else ""
            action = f" — {item['action']}" if item["action"] else ""
            add(f"{number}. **{item['title']}**{action}{refs}")
    else:
        add("Первоочередных исправлений нет.")
    add("")

    # ----------------------------------------------------------- приложения
    add("## Приложение А. Метод и ограничения")
    add("")
    add("1. **Чтение.** Документ приведён к пронумерованным строкам; на номера строк ссылаются все замечания.")
    add("2. **Нарезка.** Модель выделяет требования; агент находит каждую цитату в документе и берёт текст "
        "из документа по найденной позиции. Единицы без подтверждённой цитаты отбрасываются.")
    add("3. **Проверка требований.** Каждое требование оценивается моделью по девяти критериям п. 5.2.5 "
        "с учётом лексических маркеров п. 5.2.7, найденных словарём агента. Нарушение без замечания "
        "и цитаты в отчёт не попадает.")
    add("4. **Проверка набора.** Пять агентов с непересекающимися зонами работают параллельно: аналитик "
        "согласованности, аналитик полноты, тестировщик, специалист по безопасности и комплаенсу, редактор "
        "структуры. Цитаты замечаний сверяются с документом.")
    add("5. **Перепроверка и итог.** Оппонент — другая модель — перепроверяет критичные замечания по тексту "
        "документа; рецензент убирает дубликаты между агентами; автор итога формулирует вывод. Агент не "
        "позволяет объявить документ готовым при критичных дефектах.")
    add("")
    add("Ограничения: статический анализ текста без запуска системы и без опроса заказчика; содержание "
        "замечаний сформулировано языковой моделью и требует подтверждения аналитиком; повторный прогон "
        "может дать иные формулировки при том же наборе мест.")
    if result.notes:
        add("")
        add("Служебные заметки прогона:")
        add("")
        for note in result.notes:
            add(f"- {note}")
    add("")
    if result.dropped:
        add("## Приложение Б. Замечания, отклонённые самопроверкой")
        add("")
        add("| ID | Требования | Критерий | Суть | Причина отклонения |")
        add("| :--- | :--- | :--- | :--- | :--- |")
        for f in result.dropped:
            add(f"| {f.id or '—'} | {', '.join(f.req_ids) or '—'} | {BY_CODE[f.criterion].name} "
                f"| {_cell(_shorten(f.problem, 200))} | {_cell(f.note)} |")
        add("")
    return "\n".join(out).rstrip() + "\n"


def _requirement_card(add, result: Result, r: Requirement) -> None:
    title = f"#### {r.id}" + (f" · {r.source_id}" if r.source_id else "") + f" — {r.summary}"
    add(title)
    add("")
    place = _where(result, r.line_start, r.line_end)
    note = "" if r.quote_exact else " · _цитата восстановлена по строкам документа_"
    add(f"{place}, {KINDS.get(r.kind, r.kind)}{note}")
    add("")
    add(_blockquote(_show(r.quote)))
    add("")
    if not r.evaluated:
        add("**Результат:** модель не вернула оценку этого требования — проверьте его вручную.")
        add("")
        return
    failed = [c.name for c in REQUIREMENT_CRITERIA if r.verdicts.get(c.code) == "fail"]
    skipped = [c.name for c in REQUIREMENT_CRITERIA if r.verdicts.get(c.code) == "na"]
    # выполненные критерии видны в матрице 3.1 — здесь только нарушенные
    line = (f"**Нарушено ({len(failed)} из {len(REQUIREMENT_CRITERIA)}):** {', '.join(failed)}."
            if failed else "**Нарушений не выявлено.**")
    if skipped:
        line += f" Неприменимо: {', '.join(skipped)}."
    if r.lint:
        line += " Лексические маркеры (п. 5.2.7): " + "; ".join(f"«{hit['term']}» — {hit['category']}" for hit in r.lint) + "."
    add(line)
    add("")
    for f in r.findings:
        _finding_block(add, result, f, heading=False)
    for code, finding_id in r.systemic.items():
        add(f"{BY_CODE[code].name}: нарушение общее для большинства требований — см. замечание набора {finding_id}.")
        add("")
    # предлагаемая формулировка — там, где без неё не начать работу: есть критичное замечание
    if r.rewrite and any(f.severity == "critical" for f in r.findings):
        add("**Предлагаемая формулировка:**")
        add("")
        add(_blockquote(r.rewrite))
        add("")


def _finding_block(add, result: Result, f: Finding, heading: bool) -> None:
    criterion = BY_CODE[f.criterion]
    places = []
    for ev in f.evidence:
        where = _where(result, ev.line_start, ev.line_end)
        places.append(f"{where}: «{_inline(_show(ev.quote))}»" if ev.verified
                      else f"{where}, требование целиком")
    if heading:
        kind = SET_FINDING_TYPES.get(f.type, "дефект").capitalize()
        add(f"#### {f.id} · {kind} · {criterion.name} · {SEVERITY_LABEL[f.severity]}")
        add("")
        if len(f.req_ids) > 12:
            add(f"- **Затронутые требования** ({len(f.req_ids)}): {id_ranges(f.req_ids)}")
        elif f.req_ids:
            add("- **Затронутые требования:** " + ", ".join(_req_label(result, i) for i in f.req_ids))
        for place in places:
            add(f"- **Цитата** ({place.split(':', 1)[0]}):{place.split(':', 1)[1]}" if ": «" in place
                else f"- **Место:** {place}")
        add(f"- **Проблема:** {f.problem}")
        if f.fix:
            add(f"- **Что исправить:** {f.fix}")
    elif f.severity == "minor":
        # незначительное замечание — одной строкой
        fix = f" _Исправить:_ {f.fix}" if f.fix else ""
        add(f"**{f.id} · {criterion.name} · {SEVERITY_LABEL[f.severity]}** ({'; '.join(places)}). {f.problem}{fix}")
    else:
        add(f"**{f.id} · {criterion.name} · {SEVERITY_LABEL[f.severity]}** — {'; '.join(places)}")
        add("")
        add(f"- **Проблема:** {f.problem}")
        if f.fix:
            add(f"- **Что исправить:** {f.fix}")
    if f.challenge:
        model = f" (`{f.challenge['model']}`)" if f.challenge.get("model") else ""
        if f.challenge["status"] == "confirmed":
            add(f"- **Перепроверка оппонентом{model}:** критичность подтверждена.")
        else:
            outcome = {"downgraded": "дефект есть, но критичность завышена", "disputed": "замечание оспорено"}[
                f.challenge["status"]]
            outcome += ("; критичность снижена до существенной" if f.challenge.get("lowered")
                        else "; критичность сохранена, так как на замечание опирается итог "
                             "или оппонент оспорил слишком много замечаний")
            reason = f" — {f.challenge['reason']}" if f.challenge.get("reason") else ""
            add(f"- **Перепроверка оппонентом{model}:** {outcome}{reason}")
    add("")


# ------------------------------------------------------------------- helpers
def _where(result: Result, start: int | None, end: int | None) -> str:
    if start is None:
        return "—"
    lines = f"строка {start}" if not end or end == start else f"строки {start}–{end}"
    page = result.doc.page_of(start)
    return f"стр. {page}, {lines}" if page else lines


def _req_label(result: Result, req_id: str) -> str:
    for r in result.requirements:
        if r.id == req_id:
            return f"{r.id} ({r.source_id})" if r.source_id else r.id
    return req_id


def _evidence_place(result: Result, f: Finding) -> str:
    places = []
    for ev in f.evidence:
        place = _where(result, ev.line_start, ev.line_end)
        if place not in places:
            places.append(place)
    return "; ".join(places) or "—"


def _cell(value) -> str:
    return " ".join(str(value if value is not None else "").split()).replace("|", "\\|")


def _inline(text: str) -> str:
    return " ".join(text.split()).replace("«", "“").replace("»", "”")


def _show(quote: str) -> str:
    """Цитата для показа: без обратных кавычек и без метки языка от ограждения кода."""
    lines = [line.replace("`", "").strip() for line in quote.splitlines()]
    while lines and lines[0].lower() in {"json", "text", "bash", "sh", "http", "xml", "yaml", ""}:
        lines.pop(0)
    return "\n".join(line for line in lines if line) or quote


def _blockquote(text: str) -> str:
    return "\n".join("> " + line if line.strip() else ">" for line in text.splitlines())


def _first_sentence(text: str, limit: int = 260) -> str:
    """Первое предложение — для сводных списков; полный текст остаётся в карточке."""
    match = re.match(r"(.+?[.!?])(\s|$)", " ".join(text.split()))
    sentence = match.group(1) if match else text
    return _shorten(sentence, limit)


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _format(fmt: str) -> str:
    return {"pdf": "PDF", "docx": "DOCX", "markdown": "Markdown", "text": "текст"}.get(fmt, fmt)


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60} мин {seconds % 60} с" if seconds >= 60 else f"{seconds} с"
