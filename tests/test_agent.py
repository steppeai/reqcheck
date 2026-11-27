"""Тесты конвейера на подставной модели (без сети и без ключа).

Запуск:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reqcheck.evidence import Locator, tidy  # noqa: E402
from reqcheck.lint import find_placeholders, lint_text  # noqa: E402
from reqcheck.llm import TruncatedError, parse_json  # noqa: E402
from reqcheck.loader import DocumentError, load_document  # noqa: E402
from reqcheck.pipeline import Agent, Requirement  # noqa: E402
from reqcheck.report import render  # noqa: E402

SAMPLE = """# Лимит переводов

## Требования
* **T-1.** Клиент задаёт дневной лимит переводов от 100 до 500 000 ₸. Лимит действует сразу.
* **T-2.** Перевод сверх лимита отклоняется с понятным сообщением.

Система быстро пересчитывает остаток лимита после каждого перевода.

## Критерии приёмки
| Условие | Действие | Результат |
| :--- | :--- | :--- |
| Лимит 1 000 ₸, переведено 900 ₸ | Перевести 200 ₸ | Перевод выполнен |

## Согласование
| Подразделение | Подпись |
| :--- | :--- |
| | |

Версия: —
"""

PASSPORT = {"date": "2026-01-01", "model": "fake", "version": "test", "calls": "0", "command": "test"}


class FakeLLM:
    """Отвечает заготовками и намеренно подмешивает выдуманные цитаты."""

    def __init__(self, truncate_batches_over: int = 99, verdict: str = "yes", challenge: str = "confirmed"):
        self.calls: list[str] = []
        self.truncate_over = truncate_batches_over
        self.verdict = verdict
        self.challenge = challenge

    def complete_json(self, system: str, user: str, tag: str = "", start: int = 0, **_) -> dict:
        self.calls.append(tag)
        return getattr(self, f"_{tag}")(user)

    def _segment(self, user: str) -> dict:
        return {"requirements": [
            {"source_id": "T-1", "section": "Требования", "kind": "functional", "line_start": 4, "line_end": 4,
             "quote": "T-1. Клиент задаёт дневной лимит переводов от 100 до 500 000 ₸. Лимит действует сразу.",
             "summary": "Диапазон дневного лимита"},
            # цитата с опечатками модели — должна найтись нечётко
            {"source_id": "T-2", "section": "Требования", "kind": "functional", "line_start": 5, "line_end": 5,
             "quote": "T-2. Перевод сверх лимита отклоняеться с понятным сообщением", "summary": "Отказ сверх лимита"},
            {"source_id": "НФТ-9", "section": "", "kind": "nonfunctional", "line_start": 7, "line_end": 7,
             "quote": "Система быстро пересчитывает остаток лимита после каждого перевода.",
             "summary": "Пересчёт остатка"},
            {"source_id": None, "section": "Критерии приёмки", "kind": "acceptance", "line_start": 12,
             "line_end": 12, "quote": "Лимит 1 000 ₸, переведено 900 ₸ | Перевести 200 ₸ | Перевод выполнен",
             "summary": "Перевод сверх остатка"},
            # выдуманное требование — в документе его нет
            {"source_id": "T-7", "section": "Требования", "kind": "functional", "line_start": 40, "line_end": 40,
             "quote": "Система шифрует все данные по ГОСТ и хранит их десять лет.", "summary": "Шифрование"},
        ]}

    def _evaluate(self, user: str) -> dict:
        batch = json.loads(user.split("ТРЕБОВАНИЯ ДЛЯ ПРОВЕРКИ (JSON):\n", 1)[1])
        if len(batch) > self.truncate_over:
            raise TruncatedError("слишком длинно")
        results = []
        for item in batch:
            verdicts = {"unambiguous": "fail", "feasible": "fail"}  # feasible — без замечания
            findings = [{
                "criterion": "unambiguous", "severity": "major",
                "evidence": "сразу" if "сразу" in item["text"] else "этого фрагмента в документе нет",
                "problem": "Не задано, от какого события отсчитывается начало действия.",
                "fix": "Указать событие и интервал: [уточнить: время вступления в силу].",
            }]
            results.append({"id": item["id"], "verdicts": verdicts, "findings": findings, "rewrite": "Новая формулировка."})
        return {"results": results}

    def _set(self, user: str) -> dict:
        return {
            "criteria": [{"criterion": "set_consistent", "status": "fail", "rationale": "R-002 против R-004."}],
            "findings": [
                {"type": "contradiction", "criterion": "set_consistent", "severity": "critical",
                 "requirement_ids": ["R-002", "R-999"],
                 "evidence": [{"line": 5, "quote": "Перевод сверх лимита отклоняется"},
                              {"line": 12, "quote": "Перевод выполнен"}],
                 "problem": "Критерий приёмки ожидает выполнение перевода сверх лимита.", "fix": "Исправить критерий."},
                {"type": "gap", "criterion": "set_complete", "severity": "major", "requirement_ids": [],
                 "evidence": [{"line": 3, "quote": "Раздел о безопасности отсутствует в тексте"}],
                 "problem": "Выдуманная цитата.", "fix": ""},
                # то же противоречие, найденное другим проходом иначе — должно уйти как дубликат
                {"type": "contradiction", "criterion": "set_correct", "severity": "major",
                 "requirement_ids": ["R-004"],
                 "evidence": [{"line": 12, "quote": "Перевести 200 ₸"}],
                 "problem": "Ожидаемый результат критерия противоречит правилу отказа.", "fix": "Исправить."},
            ],
        }

    def _audit(self, user: str) -> dict:
        return {
            # F-005 цитируется в итоге — отклонить его самопроверка не может
            "drop": [{"id": "F-006", "reason": "дубликат F-005"}, {"id": "F-005", "reason": "спорно"}],
            "severity": [{"id": "F-005", "severity": "critical", "reason": "блокирует"}],
        }

    def _challenge(self, user: str) -> dict:
        return {"results": [{"id": "F-005", "status": self.challenge, "reason": "Проверено по строке L12."}]}

    def _verdict(self, user: str) -> dict:
        return {"verdict": {"development": self.verdict, "testing": "no", "rationale": "См. F-005.",
                            "priorities": [{"title": "Снять противоречие", "action": "Исправить.",
                                            "finding_ids": ["F-005", "F-404"]}]}}


def make_doc(text: str = SAMPLE, suffix: str = ".md"):
    folder = Path(tempfile.mkdtemp())
    path = folder / f"req{suffix}"
    path.write_text(text, encoding="utf-8")
    return load_document(path)


class LoaderTests(unittest.TestCase):
    def test_markdown(self):
        doc = make_doc()
        self.assertEqual(doc.title, "Лимит переводов")
        self.assertEqual(doc.fmt, "markdown")
        self.assertIn("L004| * **T-1.**", doc.numbered())

    def test_missing_and_empty(self):
        with self.assertRaises(DocumentError):
            load_document("/nonexistent/file.pdf")
        with self.assertRaises(DocumentError):
            make_doc("   \n")

    def test_organizers_document(self):
        doc = load_document(ROOT / "docs" / "requirements.md")
        self.assertEqual(doc.title, "Уведомление о расходах по карте")
        kinds = {p["kind"] for p in find_placeholders(doc)}
        self.assertIn("отметка не проставлена", kinds)
        self.assertIn("пустая строка таблицы", kinds)


class LocatorTests(unittest.TestCase):
    def setUp(self):
        self.locator = Locator(make_doc())

    def test_exact_ignores_markup(self):
        span = self.locator.find("T-1. Клиент задаёт дневной лимит переводов")
        self.assertTrue(span.exact)
        self.assertEqual((span.line_start, span.line_end), (4, 4))

    def test_table_row(self):
        span = self.locator.find("Лимит 1 000 ₸, переведено 900 ₸ | Перевести 200 ₸")
        self.assertEqual(span.line_start, 12)

    def test_fuzzy_returns_document_text(self):
        span = self.locator.find("Перевод сверх лимита отклоняеться с понятным сообщением")
        self.assertFalse(span.exact)
        self.assertIn("отклоняется", span.text)

    def test_ellipsis(self):
        span = self.locator.find("Клиент задаёт дневной лимит … Лимит действует сразу")
        self.assertEqual(span.line_start, 4)

    def test_hallucination_not_found(self):
        self.assertIsNone(self.locator.find("Система шифрует все данные по ГОСТ и хранит их десять лет."))

    def test_tidy(self):
        self.assertEqual(tidy("* **T-1.** Текст | ячейка |"), "T-1. Текст | ячейка")


class LintTests(unittest.TestCase):
    def test_markers(self):
        categories = {hit["category"] for hit in lint_text("Система быстро и удобно работает и т.д.")}
        self.assertEqual(categories, {"неопределённое время", "субъективная оценка", "открытое перечисление"})

    def test_clean_text(self):
        self.assertEqual(lint_text("Система возвращает код 404 за 200 мс."), [])


class JsonTests(unittest.TestCase):
    def test_fenced_and_wrapped(self):
        self.assertEqual(parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_json('Вот ответ: {"a": 1} — готово'), {"a": 1})
        with self.assertRaises(ValueError):
            parse_json("нет json")


class PipelineTests(unittest.TestCase):
    def run_agent(self, **kwargs):
        fake = FakeLLM(**{k: v for k, v in kwargs.items() if k in {"truncate_batches_over", "verdict", "challenge"}})
        agent = Agent(fake, make_doc(), batch_size=kwargs.get("batch_size", 8))
        return agent.run(), fake

    def test_segmentation_keeps_only_grounded_requirements(self):
        result, _ = self.run_agent()
        self.assertEqual([r.id for r in result.requirements], ["R-001", "R-002", "R-003", "R-004"])
        self.assertEqual([r.source_id for r in result.requirements], ["T-1", "T-2", None, None])
        self.assertIn("отклоняется", result.requirements[1].quote)  # текст взят из документа
        self.assertTrue(any("отброшено" in note for note in result.notes))

    def test_findings_are_grounded(self):
        result, _ = self.run_agent()
        first = result.requirements[0]
        self.assertEqual(first.verdicts["unambiguous"], "fail")
        self.assertEqual(first.verdicts["feasible"], "ok")  # fail без замечания снят
        self.assertTrue(first.findings[0].evidence[0].verified)
        self.assertEqual(first.findings[0].evidence[0].quote, "сразу")
        second = result.requirements[1]
        self.assertFalse(second.findings[0].evidence[0].verified)  # выдуманный фрагмент
        self.assertEqual(second.findings[0].evidence[0].line_start, 5)

    def test_set_findings_and_review(self):
        result, _ = self.run_agent()
        self.assertEqual(len(result.set_findings), 1)
        contradiction = result.set_findings[0]
        self.assertEqual(contradiction.id, "F-005")
        self.assertEqual(contradiction.req_ids, ["R-002", "R-004"])
        self.assertEqual([e.line_start for e in contradiction.evidence], [5, 12])
        reasons = [f.note for f in result.dropped]
        self.assertIn("ни одна цитата не найдена в документе", reasons)
        self.assertIn("дубликат F-005", reasons)
        self.assertEqual(len(result.requirements[3].findings), 1)   # замечания к требованиям не трогаются

    def test_verdict_cannot_be_yes_with_critical(self):
        result, _ = self.run_agent(verdict="yes")
        self.assertEqual(result.verdict["development"], "conditional")
        self.assertTrue(result.verdict["adjusted"])
        self.assertEqual(result.verdict["priorities"][0]["finding_ids"], ["F-005"])

    def test_opponent_confirms_critical_finding(self):
        result, fake = self.run_agent()
        finding = result.set_findings[0]
        self.assertEqual(finding.severity, "critical")
        self.assertEqual(finding.challenge["status"], "confirmed")
        self.assertEqual(finding.challenge["reason"], "Проверено по строке 12.")
        self.assertEqual(fake.calls.count("challenge"), 1)
        self.assertEqual(fake.calls.count("set"), 6)            # шесть агентов набора
        self.assertIn("критичность подтверждена", render(result, PASSPORT))

    def test_opponent_dispute_keeps_finding_but_lowers_severity(self):
        class Uncited(FakeLLM):
            def _audit(self, user: str) -> dict:
                return {}

            def _verdict(self, user: str) -> dict:
                return {"verdict": {"development": "yes", "testing": "yes", "rationale": "Замечаний мало."}}

        result = Agent(Uncited(challenge="disputed"), make_doc()).run()
        finding = result.set_findings[0]
        self.assertEqual(finding.severity, "major")
        self.assertEqual(finding.challenge["status"], "disputed")
        self.assertTrue(finding.challenge["lowered"])
        self.assertEqual(result.verdict["development"], "yes")   # критичных не осталось — «да» не корректируется
        report = render(result, PASSPORT)
        self.assertIn("замечание оспорено; критичность снижена", report)
        self.assertIn("оспорено 1", report)

    def test_opponent_cannot_lower_a_finding_the_verdict_cites(self):
        result, _ = self.run_agent(challenge="disputed", verdict="yes")   # итог ссылается на F-005
        finding = result.set_findings[0]
        self.assertEqual(finding.severity, "critical")
        self.assertFalse(finding.challenge["lowered"])
        self.assertEqual(result.verdict["development"], "conditional")
        self.assertIn("критичность сохранена", render(result, PASSPORT))

    def test_opponent_is_skipped_without_a_second_model(self):
        fake = FakeLLM()
        fake.independent_review = False
        result = Agent(fake, make_doc()).run()
        self.assertEqual(fake.calls.count("challenge"), 0)
        self.assertEqual(result.set_findings[0].challenge, {})
        self.assertTrue(any("Оппонент не запускался" in note for note in result.notes))

    def test_verdict_accepts_priorities_next_to_verdict(self):
        class Flat(FakeLLM):
            def _verdict(self, user: str) -> dict:
                return {"verdict": {"development": "no", "testing": "no", "rationale": "См. F-005."},
                        "priorities": [{"title": "Снять противоречие", "action": "Исправить.",
                                        "finding_ids": ["F-005"]}]}

        result = Agent(Flat(), make_doc()).run()
        self.assertEqual(result.verdict["priorities"][0]["title"], "Снять противоречие")
        self.assertEqual(result.verdict["rationale"], "См. F-005.")

    def test_plain_text_is_split_at_numbered_headings(self):
        body = "\n".join(
            [f"{n} РАЗДЕЛ {n}" if i == 0 else f"{n}.{i} Система должна выполнять операцию {n}.{i} без ошибок."
             for n in range(1, 13) for i in range(0, 14)]
        )
        agent = Agent(FakeLLM(), make_doc(body, ".txt"))
        chunks = agent._chunks()
        self.assertGreater(len(chunks), 2)
        for start, _ in chunks[1:]:
            self.assertRegex(agent.doc.lines[start - 1].text, r"^\d+(\.\d+)? ")

    def test_truncated_segmentation_is_split_and_retried(self):
        class Tight(FakeLLM):
            def _segment(self, user: str) -> dict:
                if user.count("\nL") > 6:              # больше шести строк — ответ «не уместился»
                    raise TruncatedError("слишком длинно")
                return super()._segment(user)

        fake = Tight()
        result = Agent(fake, make_doc()).run()
        self.assertGreater(fake.calls.count("segment"), 2)     # часть поделена и отправлена заново
        self.assertEqual([r.source_id for r in result.requirements][:2], ["T-1", "T-2"])

    def test_long_requirements_go_alone_and_first(self):
        long_text = "Система должна " + "обрабатывать платёж и записывать журнал, " * 40
        body = "# Док\n\n" + "\n".join(
            [f"* **T-{i}.** {long_text if i in (2, 5) else 'Система должна отвечать за 200 мс.'}" for i in range(1, 9)]
        )
        agent = Agent(FakeLLM(), make_doc(body), batch_size=3)
        agent.requirements = [
            Requirement(id=f"R-{i:03d}", source_id=None, section="", kind="functional",
                        quote=long_text if i in (2, 5) else "Система должна отвечать за 200 мс.",
                        summary="", line_start=i, line_end=i, quote_exact=True)
            for i in range(1, 9)
        ]
        batches = agent._batches()
        self.assertEqual([len(b) for b in batches[:2]], [1, 1])            # длинные — по одному и первыми
        self.assertEqual({b[0].id for b in batches[:2]}, {"R-002", "R-005"})
        self.assertEqual(sum(len(b) for b in batches), 8)
        self.assertTrue(all(len(b) <= 3 for b in batches))

    def test_truncated_batch_is_split(self):
        result, fake = self.run_agent(truncate_batches_over=2)
        self.assertTrue(all(r.evaluated for r in result.requirements))
        self.assertEqual(fake.calls.count("evaluate"), 3)

    def test_line_references_are_readable(self):
        from reqcheck.pipeline import _refs
        self.assertEqual(_refs("противоречит критерию в L064 и Ф-4 (L040)"),
                         "противоречит критерию в строке 64 и Ф-4 (строка 40)")
        self.assertEqual(_refs("см. L007, из L120"), "см. строка 7, из строки 120")

    def test_repeated_style_remarks_become_one_set_finding(self):
        class Styled(FakeLLM):
            def _evaluate(self, user: str) -> dict:
                batch = json.loads(user.split("ТРЕБОВАНИЯ ДЛЯ ПРОВЕРКИ (JSON):\n", 1)[1])
                return {"results": [{"id": item["id"], "verdicts": {}, "findings": [
                    {"criterion": "conforming", "severity": "minor", "evidence": "",
                     "problem": "Нет идентификатора и модальности «должен».", "fix": "Добавить."},
                    {"criterion": "verifiable", "severity": "major", "evidence": "",
                     "problem": "Нельзя измерить.", "fix": "Задать порог."}], "rewrite": "Текст."} for item in batch]}

            def _audit(self, user: str) -> dict:
                return {}

            def _verdict(self, user: str) -> dict:
                return {}

        result = Agent(Styled(), make_doc()).run()
        style = [f for f in result.set_findings if f.type == "structure"]
        self.assertEqual(len(style), 1)
        self.assertEqual(style[0].req_ids, ["R-001", "R-002", "R-003", "R-004"])
        for r in result.requirements:
            self.assertEqual([f.criterion for f in r.findings], ["verifiable"])
            self.assertEqual(r.verdicts["conforming"], "fail")
            self.assertEqual(r.systemic, {"conforming": style[0].id})
        report = render(result, PASSPORT)
        self.assertEqual(report.count("Нет идентификатора и модальности"), 0)
        self.assertIn(f"см. сводное замечание набора **{style[0].id}**", report)

    def test_report_has_all_sections(self):
        result, _ = self.run_agent()
        report = render(result, PASSPORT)
        for heading in [
            "## Коротко", "## 1. Паспорт прогона", "## 2. Как агент нарезал требования",
            "## 3. Проверка каждого требования", "## 4. Проверка всего набора требований",
            "## 5. Сводка", "## 6. Итог", "### Что исправить в первую очередь",
        ]:
            self.assertIn(heading, report)
        self.assertIn("| R-001 | T-1 | строка 4 |", report)
        self.assertIn("— (нет)", report)
        self.assertIn("строка 12", report)
        self.assertIn("Противоречивые формулировки", report)
        self.assertNotIn("шифрует", report)


class HtmlReportTests(unittest.TestCase):
    def setUp(self):
        from reqcheck.htmlreport import to_html
        self.result = Agent(FakeLLM(), make_doc()).run()
        self.page = to_html(render(self.result, PASSPORT))

    def test_structure_survives(self):
        self.assertIn("<h2>Коротко</h2>", self.page)
        self.assertIn("<h2>6. Итог</h2>", self.page)
        self.assertIn("<table>", self.page)
        self.assertIn("<blockquote>", self.page)
        self.assertNotIn("**", self.page)
        self.assertNotIn("| :---", self.page)

    def test_ids_link_to_cards(self):
        self.assertIn('<h4 id="R-001">', self.page)
        self.assertIn('<h4 id="F-005">', self.page)            # замечание набора
        self.assertIn('<p id="F-001">', self.page)             # замечание к требованию
        self.assertIn('<a href="#F-005">F-005</a>', self.page)
        self.assertIn('<a href="#R-001">R-001</a>', self.page)
        self.assertNotIn('href="#F-006"', self.page)           # отклонённое замечание карточки не имеет

    def test_document_text_is_escaped(self):
        from reqcheck.htmlreport import to_html
        page = to_html("# Заголовок\n\n> <script>alert(1)</script>\n\n- **Проблема:** a < b и `<b>`\n")
        self.assertNotIn("<script>", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("<code>&lt;b&gt;</code>", page)


if __name__ == "__main__":
    unittest.main()
