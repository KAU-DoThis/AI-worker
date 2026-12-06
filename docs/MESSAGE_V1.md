# 워커 메시지 형식 v1

기준은 AI 서버 레포의 `docs/WORKER_PROTOCOL.md`다. **남은 것은 맨 아래에 적었다.**
구현과 검사: `ai_worker/schemas/v1.py`, `tests/unit/test_v1_codec.py`.

## 공통 (요청)

| 칸 | 필수 | 값 |
|---|---|---|
| `version` | O | 정수 `1` |
| `task` | O | `"jeff.decide"`, `"llm.chat"`, 검색 큐는 `"web.search"`·`"web.fetch"`. 받은 큐와 다르면 `UNSUPPORTED_TASK` |
| `request_id` | O | 소문자 UUIDv4. 결과에 그대로 붙는다 |
| `reply_to` | O | 노드 설정의 결과 큐 주소와 글자까지 같아야 한다 |
| `expires_at` | O | UTC 초, 양의 정수. 이미 지났으면 추론 없이 `EXPIRED_REQUEST` |
| `payload` | O | 종류별 (아래). `model`은 이 안에 있다: 영문·숫자·`. _ : / -`, 1~128자. 검색 요청엔 `model`이 없다 |

- 이 밖의 칸이 있으면 `INVALID_PAYLOAD`.
- 형식 오류: 크기 상한(기본 256KB) 초과, 중첩 64단 초과, 중복 키, `NaN`·`Infinity`·범위 밖 숫자, UTF-8로 못 바꾸는 문자열.
- **`request_id`와 `reply_to`를 둘 다 믿을 수 있을 때만 답한다.** 아니면(크기·중첩 초과 포함) 답하지도 지우지도 않고 요청 큐의 redrive 정책에 맡긴다.

## Jeff 요청 `payload`

| 칸 | 값 |
|---|---|
| `model` | 별칭. node.yaml의 모델 이름과 같아야 한다 (예: `merchant-route`) |
| `state` | 판단할 상태 (객체). 그대로 Jeff에 넘긴다 |
| `choices` | 둘 이상의 `{id, description}`. 순서대로, `id`는 겹치지 않게. `description`도 그대로 Jeff에 넘긴다 |
| `instructions` | 지시문. 없어도 된다 |

- 이 밖의 칸은 `INVALID_PAYLOAD`. 선택지 수나 입력 길이(8192 토큰)가 모델 한계를 넘어도 `INVALID_PAYLOAD`.
- 확률은 학습 때와 같은 `state` 칸·선택지 문장·지시문을 받을 때만 믿을 수 있다. 문장은 AI 서버가 보낸다. 워커는 문장을 들고 있지 않다.

Jeff 성공 `result`: `{"choice": "slm", "probabilities": {"slm": 0.83, "ask": 0.17}}`. `choice`는 확률이 가장 높은 것을 적기만 한다. 문턱과 최종 결정은 AI 서버가 한다.

## LLM 요청 `payload`

| 칸 | 값 |
|---|---|
| `model` | 별칭. node.yaml의 모델 이름과 같아야 한다 (예: `default`) |
| `messages` | 한 개 이상. system·user는 글자, assistant는 글자와 `tool_calls`, tool은 `tool_call_id`와 글자 |
| `tools` | `{name, description, parameters}` 목록. 없으면 `[]` |
| `options` | `temperature` 0~2 (0.3), `max_tokens` 1~32768 (1024), `top_p` 0 초과 1 이하 (1). 다른 칸은 거부 |
| `response_format` | 없음·`null`, 또는 `{"type": "json_schema", "schema": {"type": "object", …}}` |

- `tools`와 `response_format`을 같이 쓰면 `UNSUPPORTED_FEATURE`.
- 생각 끄기 같은 모델별 칸은 요청에 없다. node.yaml의 `extra_body`에 적는다.

LLM 성공 `result`: `{"content", "tool_calls": [{"id", "name", "arguments"(객체)}], "finish_reason": "stop|tool_calls|length", "structured_output"}`

- 빈 답, 못 푸는 도구 인자·구조화 출력은 `INFERENCE_FAILED`. 스키마에 맞는지는 AI 서버가 검사한다.
- `length`면 도구 호출과 구조화 출력은 비어 있다.

## 검색 요청 `payload` (승현 형식, D61)

검색 큐 하나에 두 작업. `payload`엔 칸이 하나뿐이고 `model`이 없다 (검색 엔진은 노드의 검색 큐 설정).
자세한 변환·예시·실패 표는 README의 「SHS Search 연결」.

| `task` | `payload` | 성공 `result` |
|---|---|---|
| `web.search` | `{"query": "<검색어>"}` | `{"results": [{"url", "title", "snippet", "source"}]}` |
| `web.fetch` | `{"url": "<주소>"}` | `{"requested_url", "url", "title", "content"}` |

- `query`·`url`은 비지 않은 글자. 다른 칸이 있으면 `INVALID_PAYLOAD`. 값 판단(길이·주소 모양·막을 주소)은 검색 서버가 한다.
- 본문을 못 가져오면(검색 서버 `success: false`) `PAGE_UNAVAILABLE` (재시도 가능).

## 결과 (공용 결과 큐)

```json
{"version": 1, "request_id": "<요청과 같음>", "ok": true, "result": {"choice": "slm", "probabilities": {"slm": 0.83, "ask": 0.17}}, "error": null}
{"version": 1, "request_id": "<요청과 같음>", "ok": false, "result": null,
 "error": {"code": "INVALID_PAYLOAD", "message": "Request does not match the protocol.", "retryable": false}}
```

| 오류 코드 | 재시도 가능 | 뜻 |
|---|---|---|
| `MODEL_UNAVAILABLE` | O | 엔진 꺼짐·종료·연결 끊김·GPU 메모리 부족 |
| `MODEL_TIMEOUT` | O | 모델 자체의 시간 초과. 지금은 보내지 않는다 |
| `UNSUPPORTED_MODEL` | X | 이 노드에 없는 모델 |
| `UNSUPPORTED_TASK` | X | 이 큐가 받지 않는 작업 |
| `UNSUPPORTED_FEATURE` | X | 모델이 못 하거나 프로토콜이 막은 기능 |
| `INVALID_PAYLOAD` | X | 형식 오류 |
| `EXPIRED_REQUEST` | X | 요청 기한이 지남 (추론 전·추론 중 모두) |
| `INFERENCE_FAILED` | X | 엔진이 거절한 옵션 등 |
| `PAGE_UNAVAILABLE` | O | 웹페이지 본문을 못 가져옴 (검색 서버 `success: false`) |

`message`는 코드마다 고정된 문장이다. 재시도할지는 AI 서버가 정한다. 워커는 스스로 재시도하지 않는다.

## 아직 안 맞춘 것
- 같은 `request_id`가 다시 왔을 때 같은 결과 재전송
