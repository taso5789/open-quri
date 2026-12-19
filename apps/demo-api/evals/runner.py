"""demo-api の /v1/chat に質問を送り、応答時間とトレースを組にして保存する

画面（learning-app）と同じ POST /v1/chat を、スコープなし・新しいスレッドで 1 問ずつ呼ぶ。
回答は SSE で届くので、送ってから最初の text-delta までを TTFT、[DONE] までを総時間とする。
検索・引用・トークン数は、demo-api が QURI_TRACE_FILE に書くトレースの 1 行から読む。
トレースは質問文で突き合わせる（1 問ずつ送るので取り違えない）。
"""

import json
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class ChatTiming:
    text: str
    ttft_s: float | None
    total_s: float
    errors: list[dict]


def parse_sse_lines(
    lines: Iterable[bytes], clock: Callable[[], float], started: float
) -> ChatTiming:
    """SSE の行を読み、本文と TTFT を返す（テストのため HTTP から切り離す）。"""
    text: list[str] = []
    errors: list[dict] = []
    ttft: float | None = None
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        if payload == "[DONE]":
            break
        try:
            event = json.loads(payload)
        except ValueError:
            continue
        kind = str(event.get("type"))
        if kind == "text-delta":
            delta = event.get("delta", "")
            if delta and ttft is None:
                ttft = clock() - started
            text.append(delta)
        elif "error" in kind.lower() or "errorText" in event:
            errors.append(event)
    return ChatTiming(text="".join(text), ttft_s=ttft, total_s=clock() - started, errors=errors)


def post_chat(base_url: str, question: str, timeout: float) -> ChatTiming:
    body = json.dumps({"message": question, "request_token": str(uuid.uuid4())}).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return parse_sse_lines(response, time.perf_counter, started)


def _read_traces(path: Path, start: int) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    return [json.loads(line) for line in lines[start:]]


def _count_traces(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def find_trace(path: Path, start: int, question: str) -> dict | None:
    matches = [
        t for t in _read_traces(path, start) if t.get("question", "").strip() == question.strip()
    ]
    return matches[-1] if matches else None


def ask(
    base_url: str,
    traces_path: Path,
    question: str,
    *,
    timeout: float = 300,
    trace_wait_s: float = 10,
) -> dict:
    """1 問送り、記録（本文・TTFT・総時間・エラー・トレース）を返す。"""
    before = _count_traces(traces_path)
    try:
        timing = post_chat(base_url, question, timeout)
        http_error = None
    except urllib.error.HTTPError as e:
        timing = ChatTiming("", None, 0.0, [])
        http_error = f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}"
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        timing = ChatTiming("", None, 0.0, [])
        http_error = f"{type(e).__name__}: {e}"
    trace = None
    deadline = time.monotonic() + trace_wait_s
    while not http_error:
        trace = find_trace(traces_path, before, question)
        if trace is not None or time.monotonic() > deadline:
            break
        time.sleep(0.3)  # トレースは会話の保存のあとに書かれる
    return {
        "sse_text": timing.text,
        "ttft_s": None if timing.ttft_s is None else round(timing.ttft_s, 3),
        "total_s": round(timing.total_s, 3),
        "errors": timing.errors,
        "http_error": http_error,
        "trace": trace,
    }


def run(
    items: list[dict],
    *,
    base_url: str,
    traces_path: Path,
    out_path: Path,
    label: str,
    repeats: int = 1,
    pace_s: float = 0,
    retries: int = 3,
    retry_wait_s: float = 30,
    log: Callable[[str], None] = print,
) -> int:
    """items（id と question を持つ dict）を repeats 回ずつ送り、out_path に 1 行ずつ追記する。

    すでに out_path にある (label, repeat, id) は送らない（途中で止まっても続きから再開できる）。
    戻り値は、トレースが得られなかった件数。
    """
    done: set[tuple[str, int, str]] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("trace") is not None:
                    done.add((rec["label"], rec["repeat"], rec["id"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    first = True
    for repeat in range(repeats):
        for item in items:
            if (label, repeat, item["id"]) in done:
                continue
            if not first and pace_s:
                time.sleep(pace_s)
            first = False
            record: dict = {}
            for attempt in range(1, retries + 1):
                record = ask(base_url, traces_path, item["question"])
                if record["trace"] is not None:
                    break
                reason = record["http_error"] or record["errors"] or "トレースが残らなかった"
                log(f"  {item['id']} 送り直し前 {attempt}/{retries}: {str(reason)[:200]}")
                if attempt < retries:
                    time.sleep(retry_wait_s)
            out = {
                "id": item["id"],
                "label": label,
                "repeat": repeat,
                "asked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "attempts": attempt,
                **record,
            }
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            trace = record["trace"]
            if trace is None:
                failed += 1
                log(f"{label} r{repeat} {item['id']} 失敗")
                continue
            usage = trace.get("usage") or {}
            log(
                f"{label} r{repeat} {item['id']} ttft={record['ttft_s']} total={record['total_s']} "
                f"検索{len(trace.get('tool_calls', []))} 引用{len(trace.get('citations', []))} "
                f"in={usage.get('input_tokens')} out={usage.get('output_tokens')}"
            )
    return failed
