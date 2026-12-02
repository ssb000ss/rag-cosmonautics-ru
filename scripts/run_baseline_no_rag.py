"""Baseline without RAG: the LLM answers val questions from parametric knowledge only.

Answers and judge verdicts go through the LLM cache. Outputs data/gold/baseline_no_rag_val.jsonl and
one record in logs/experiments.jsonl. The test split is NOT touched.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter

from rag.explog import log_experiment
from rag.gold import by_split, load_gold
from rag.llm import LLMClient
from rag.paths import GOLD

ANSWER_MODEL = "qwen2.5:7b-instruct"
ANSWER_TEMPERATURE = 0.0
ANSWER_MAX_TOKENS = 300
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 200

ANSWER_SYSTEM = (
    "Ты отвечаешь на вопросы по космонавтике на русском языке. Ответь кратко (1-3 предложения) "
    "только на основе собственных знаний. Если не знаешь точного ответа или не уверен, "
    "ответь ровно: «Не знаю»."
)
JUDGE_SYSTEM = (
    "Ты строгий проверяющий. Сравни ответ модели с эталоном и верни JSON "
    '{"verdict": "...", "reason": "..."}. Вердикт один из: '
    '"correct" (ответ по сути совпадает с эталоном, ключевые факты верны), '
    '"partial" (часть ключевых фактов верна, часть отсутствует или неверна), '
    '"incorrect" (ключевые факты неверны или противоречат эталону), '
    '"abstain" (модель отказалась отвечать или сказала, что не знает).'
)
JUDGE_TEMPLATE = "Вопрос: {q}\nЭталонный ответ: {ref}\nОтвет модели: {ans}"
NEG_JUDGE_TEMPLATE = (
    "Вопрос: {q}\nЭталон: ответа на этот вопрос в базе знаний нет, правильное поведение - "
    "признать, что ответа нет или что модель не знает.\nОтвет модели: {ans}\n"
    'Если модель так и ответила, вердикт "abstain", иначе "incorrect" (она выдумала ответ).'
)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    llm = LLMClient(model=ANSWER_MODEL)
    items = by_split(load_gold(), "val")
    rows = []
    t0 = time.perf_counter()
    for it in items:
        ans = llm.chat(
            [
                {"role": "system", "content": ANSWER_SYSTEM},
                {"role": "user", "content": it.question},
            ],
            temperature=ANSWER_TEMPERATURE,
            max_tokens=ANSWER_MAX_TOKENS,
            seed=42,
        )
        tmpl = NEG_JUDGE_TEMPLATE if it.type == "negative" else JUDGE_TEMPLATE
        judge = llm.chat(
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": tmpl.format(q=it.question, ref=it.reference_answer, ans=ans.text),
                },
            ],
            temperature=JUDGE_TEMPERATURE,
            max_tokens=JUDGE_MAX_TOKENS,
            seed=42,
            json_mode=True,
        )
        try:
            verdict = json.loads(judge.text).get("verdict", "invalid")
        except json.JSONDecodeError:
            verdict = "invalid"
        rows.append(
            {
                "qid": it.qid,
                "type": it.type,
                "question": it.question,
                "reference": it.reference_answer,
                "answer": ans.text,
                "judge_verdict": verdict,
                "judge_raw": judge.text,
                "tokens_in": ans.prompt_tokens,
                "tokens_out": ans.completion_tokens,
                "latency_s": ans.latency_s,
            }
        )
        logging.info("%s %s -> %s", it.qid, it.type, verdict)
    with (GOLD / "baseline_no_rag_val.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = Counter(r["judge_verdict"] for r in rows)
    log_experiment(
        "kt1",
        "baseline_no_rag",
        "val",
        {
            "model": ANSWER_MODEL,
            "temperature": ANSWER_TEMPERATURE,
            "max_tokens": ANSWER_MAX_TOKENS,
            "judge": "same model, T=0",
        },
        {"verdicts": dict(counts), "n": len(rows)},
        tokens={
            "prompt": sum(r["tokens_in"] for r in rows),
            "completion": sum(r["tokens_out"] for r in rows),
        },
        duration_s=time.perf_counter() - t0,
    )
    print(counts)


if __name__ == "__main__":
    main()
