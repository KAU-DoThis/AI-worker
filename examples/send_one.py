"""큐에 요청 하나를 넣어 왕복을 확인하는 스크립트 (개발용). (6단계)

    python examples/send_one.py --config node.yaml jeff "명동칼국수"
    python examples/send_one.py --config node.yaml llm "안녕이라고만 답해"
    python examples/send_one.py --config node.yaml search "생활비 절약 방법"        (웹 검색)
    python examples/send_one.py --config node.yaml fetch "https://www.python.org/"  (본문 수집)

- 큐 주소·모델 이름은 node.yaml에서 읽는다 (그 task의 첫 큐, 그 큐의 첫 모델).
- 결과 큐에서 자기 request_id인 결과만 지운다. 남의 결과는 바로 다시 보이게 돌려놓는다.
- Jeff 선택지·지시문은 학습 때 문장 그대로 (Fintris 분류용 Jeff 프롬프트). 워커는 이 문장을 모른다 — 요청에 실려 온다.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import uuid

import boto3
import yaml

SLM = ("The merchant or payee name gives enough hints about what was bought (a local restaurant, a company name, an "
       "app store bill), so the in-house small model can pick the spending category.")
ASK = ("What was bought cannot be known from the data (a payment gateway such as PAYCO, an open market, or a personal "
       "transfer to a person), so ask the user what it was.")
INSTRUCTIONS = ("This card or bank transaction was not matched by the merchant dictionary, fuzzy matching or embeddings. "
                "Decide whether the in-house small model can classify it into a spending category, or whether the user "
                "must be asked.")


def build(task: str, model: str, text: str, ttl_s: float, reply_to: str) -> dict:
    wire = {"jeff": "jeff.decide", "llm": "llm.chat", "search": "search.query", "fetch": "search.fetch"}[task]
    msg = {"version": 1, "task": wire, "request_id": str(uuid.uuid4()),
           "reply_to": reply_to, "expires_at": math.ceil(time.time() + ttl_s)}
    if task == "jeff":
        msg["payload"] = {"model": model, "state": {"merchant_or_payee": text, "amount": 9000, "direction": "OUT",
                                    "account_type": "CARD", "occurred_at": "2026-11-18T12:30"},
                          "choices": [{"id": "slm", "description": SLM}, {"id": "ask", "description": ASK}],
                          "instructions": INSTRUCTIONS}
    elif task == "search":
        msg["payload"] = {"model": model, "q": text, "language": "ko-KR"}
    elif task == "fetch":
        msg["payload"] = {"model": model, "url": text, "max_chars": 3000}
    else:
        msg["payload"] = {"model": model, "messages": [{"role": "user", "content": text}],
                          "options": {"temperature": 0.2, "max_tokens": 64}}
    return msg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="node.yaml")
    ap.add_argument("--wait", type=float, default=120.0, help="결과를 기다릴 최대 초")
    ap.add_argument("task", choices=["jeff", "llm", "search", "fetch"])
    ap.add_argument("text")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    queue = next(q for q in cfg["queues"] if q["task"] == {"fetch": "search"}.get(args.task, args.task))
    result_url = cfg["result_queue"]["url"]
    sqs = boto3.client("sqs", region_name=(cfg.get("aws") or {}).get("region"))

    msg = build(args.task, queue["models"][0], args.text, args.wait, result_url)
    rid = msg["request_id"]
    sent_at = time.monotonic()
    sqs.send_message(QueueUrl=queue["url"], MessageBody=json.dumps(msg, ensure_ascii=False))
    print(f"보냄: {rid} → {queue['name']} 큐 (모델 {queue['models'][0]})")

    while time.monotonic() - sent_at < args.wait:
        got = sqs.receive_message(QueueUrl=result_url, MaxNumberOfMessages=10, WaitTimeSeconds=10)
        for m in got.get("Messages", []):
            try:
                body = json.loads(m["Body"])
            except ValueError:
                body = {}
            if body.get("request_id") == rid:
                sqs.delete_message(QueueUrl=result_url, ReceiptHandle=m["ReceiptHandle"])
                print(f"받음: {time.monotonic() - sent_at:.1f}초")
                print(json.dumps(body, ensure_ascii=False, indent=2))
                return 0 if body.get("error") is None else 1
            sqs.change_message_visibility(QueueUrl=result_url, ReceiptHandle=m["ReceiptHandle"], VisibilityTimeout=0)
    print(f"시간 초과: {args.wait:.0f}초 안에 {rid} 결과 없음", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
