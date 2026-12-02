"""Prompts and helpers for LLM-assisted gold set generation.

The LLM only proposes candidates. Every candidate is then reviewed by a human against the
document text (see ``scripts/review_gold.py`` and ``data/gold/review.json``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from rag.eda import COMMENT_RE, REF_RE, TAG_RE

GEN_MODEL = "qwen2.5:7b-instruct"
GEN_TEMPERATURE = 0.7
GEN_MAX_TOKENS = 700

STYLES = {
    "formal": "формальный, грамотный, полное предложение",
    "colloquial": "разговорный, как будто пишет обычный человек в чате, без канцелярита",
    "short": "очень короткий, не больше 6 слов, например «что такое X?»",
    "detailed": "развёрнутый: 2 предложения, с небольшим контекстом, зачем это спрашивается",
}

SYSTEM = (
    "Ты помогаешь составлять оценочный набор вопросов для поиска по базе статей русской "
    "Википедии о космонавтике. Отвечай строго JSON-объектом без пояснений."
)

FACTUAL_PROMPT = """Ниже фрагмент статьи «{title}» (текст может содержать остатки вики-разметки).

{text}

Задача: придумай ОДИН фактический вопрос, ответ на который находится в этом фрагменте
(конкретная цифра, дата, название, место, участник). Требования:
- вопрос должен быть понятен без фрагмента: назови объект по имени, не пиши «в тексте», «в статье»;
- ответ должен быть однозначным и взят из фрагмента;
- стиль вопроса: {style}.
Верни JSON: {{"question": "...", "answer": "краткий ответ", "quote": "дословная цитата из \
фрагмента (одно-два предложения или строка параметра), подтверждающая ответ"}}"""

COMPOUND_PROMPT = """Ниже два фрагмента из разных статей: A «{title_a}» и B «{title_b}».

[A]
{text_a}

[B]
{text_b}

Задача: придумай ОДИН составной вопрос, для ответа на который нужны данные из ОБОИХ фрагментов
(сравнение, разница, сумма, «что общего», «какой из двух»). Требования:
- вопрос должен быть понятен без фрагментов: назови объекты по именам, не пиши «в тексте»;
- ответ однозначный и получается только при объединении A и B;
- стиль вопроса: {style}.
Верни JSON: {{"question": "...", "answer": "ответ с коротким пояснением", "quote_a": "дословная \
цитата из A", "quote_b": "дословная цитата из B"}}"""

ABSTRACT_PROMPT = """Ниже фрагмент статьи «{title}» (текст может содержать остатки вики-разметки).

{text}

Задача: придумай ОДИН абстрактный вопрос о теме, тенденции, причинах или значении того, о чём
говорит фрагмент (например: «как менялось…», «почему…», «какую роль играл…»). Ответ не должен быть
одной цифрой или датой, но должен опираться на фрагмент. Требования:
- вопрос понятен без фрагмента: назови тему/объект по имени, не пиши «в тексте»;
- стиль вопроса: {style}.
Верни JSON: {{"question": "...", "answer": "ответ в 2-3 предложениях по фрагменту", "quote": \
"дословная цитата из фрагмента, на которую опирается ответ"}}"""

NEGATIVE_PROMPT = """Тема: космонавтика. Объект: «{title}».

Задача: придумай ОДИН конкретный фактический вопрос про этот объект (дата, масса, состав экипажа,
результат, параметр орбиты, разработчик), который мог бы задать пользователь базы знаний.
Требования: вопрос понятен без контекста, объект назван по имени; стиль вопроса: {style}.
Верни JSON: {{"question": "..."}}"""


def llm_view(text: str) -> str:
    """Semi-clean view for the LLM: keeps infobox parameters and body, drops refs/links syntax."""
    text = COMMENT_RE.sub(" ", text)
    text = REF_RE.sub("", text)
    text = re.sub(r"\[\[(?:Файл|File|Изображение|Категория|Category):[^\]]*\]\]", "", text)
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\{\{(?:[^{}|]*\|)?([^{}|]*)\}\}", r"\1", text)  # simple templates -> label
    text = TAG_RE.sub(" ", text)
    text = text.replace("'''", "").replace("''", "")
    text = re.sub(r"^\s*\|\s*", "", text, flags=re.M)  # infobox "|key = value" -> "key = value"
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


def window(view: str, max_chars: int, start: int = 0) -> str:
    """Take up to ``max_chars`` of the view starting at line boundary near ``start``."""
    if start:
        nl = view.find("\n", start)
        start = nl + 1 if nl != -1 else start
    return view[start : start + max_chars]


@dataclass(frozen=True)
class Parsed:
    data: dict | None
    error: str = ""


def parse_json(text: str) -> Parsed:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return Parsed(None, f"bad json: {exc}")
    if not isinstance(obj, dict):
        return Parsed(None, "json is not an object")
    return Parsed(obj)


def quote_in_view(quote: str, view: str) -> bool:
    """Whitespace-insensitive verbatim check of a quote against the document view."""
    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()  # noqa: E731
    return bool(quote) and norm(quote) in norm(view)


def inject_typos(question: str, rng, n_words: int = 2) -> str:
    """Deterministic typo noise: swap two adjacent letters, drop a letter or double one."""
    words = question.split(" ")
    idx = [i for i, w in enumerate(words) if i > 0 and len(re.sub(r"\W", "", w)) >= 6]
    rng.shuffle(idx)
    for i in idx[:n_words]:
        w = words[i]
        pos = rng.randint(1, len(w) - 3)
        if not (w[pos].isalpha() and w[pos + 1].isalpha()):
            continue
        op = rng.choice(["swap", "drop", "double"])
        if op == "swap":
            w = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2 :]
        elif op == "drop":
            w = w[:pos] + w[pos + 1 :]
        else:
            w = w[:pos] + w[pos] + w[pos:]
        words[i] = w
    return " ".join(words)


COMPOUND_V2_PROMPT = """Ниже карточки двух объектов космонавтики: A «{title_a}» и B «{title_b}».

[A]
{text_a}

[B]
{text_b}

Общие параметры, у которых есть значение и у A, и у B: {shared}.

Задача: выбери один из общих параметров и придумай ОДИН вопрос, который требует сопоставить
значения этого параметра у A и у B (что больше / на сколько отличается / чему равна сумма /
что раньше). Требования:
- в вопросе назови оба объекта по именам; не пиши «в тексте», «в карточке», «параметр A»;
- ответ должен однозначно следовать из значений в A и B (при расчёте покажи арифметику);
- стиль вопроса: {style}.
Верни JSON: {{"question": "...", "answer": "ответ с арифметикой", "quote_a": "дословная строка \
параметра из A", "quote_b": "дословная строка параметра из B"}}"""

PARAM_RE = re.compile(r"^\s*([^\s=|{}][^=|{}\n]{0,40}?)\s*=\s*([^\n]{1,120})$", re.M)


def infobox_params(view: str, limit: int = 3500) -> dict[str, str]:
    """Key -> value pairs from the infobox part of an llm_view (first ``limit`` chars)."""
    params: dict[str, str] = {}
    for key, value in PARAM_RE.findall(view[:limit]):
        value = value.strip()
        if value and re.search(r"\d", value):
            params.setdefault(key.strip().lower(), value)
    return params
