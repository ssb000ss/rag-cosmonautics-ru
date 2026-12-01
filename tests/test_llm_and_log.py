import json

from rag.explog import log_experiment, read_log
from rag.llm import LLMClient, prompt_hash


def test_prompt_hash_is_stable_and_sensitive():
    msgs = [{"role": "user", "content": "привет"}]
    h1 = prompt_hash("m", msgs, 0.0, 10, 42, False)
    assert h1 == prompt_hash("m", msgs, 0.0, 10, 42, False)
    assert h1 != prompt_hash("m", msgs, 0.1, 10, 42, False)
    assert h1 != prompt_hash("m2", msgs, 0.0, 10, 42, False)
    assert h1 != prompt_hash("m", msgs, 0.0, 10, 42, True)


def test_cache_hit_skips_network(tmp_path):
    cache = tmp_path / "c.jsonl"
    msgs = [{"role": "user", "content": "q"}]
    key = prompt_hash("m", msgs, 0.0, 10, 42, False)
    cache.write_text(
        json.dumps(
            {
                "key": key,
                "text": "ответ",
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "latency_s": 0.5,
            }
        )
        + "\n"
    )
    client = LLMClient(model="m", base_url="http://127.0.0.1:1/v1", cache_path=cache)
    resp = client.chat(msgs, temperature=0.0, max_tokens=10)
    assert resp.cached and resp.text == "ответ"
    assert client.usage["cache_hits"] == 1


def test_experiment_log_roundtrip(tmp_path):
    path = tmp_path / "exp.jsonl"
    log_experiment("kt1", "baseline", "val", {"model": "x"}, {"acc": 0.5}, path=path)
    log_experiment("kt1", "other", "test", {"model": "y"}, {"acc": 0.7}, path=path)
    df = read_log(path)
    assert list(df["name"]) == ["baseline", "other"]
    assert df["metrics.acc"].tolist() == [0.5, 0.7]


def test_experiment_log_rejects_bad_split(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        log_experiment("kt1", "x", "dev", {}, {}, path=tmp_path / "e.jsonl")
