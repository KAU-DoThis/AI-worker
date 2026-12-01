# 워커 메시지 형식 v1 (잠정)

AI 서버 ↔ 워커 큐 메시지. **승현 형식이 확정되기 전까지의 잠정안이다.** 바뀌면 `ai_worker/schemas/v1.py`를 고친다.
구현과 검사: `ai_worker/schemas/v1.py`, `tests/unit/test_v1_codec.py`.

## 공통 (요청)

| 칸 | 필수 | 값 |
|---|---|---|
| `v` | O | `1` |
| `task` | O | `"jeff"` 또는 `"llm"`. 받은 큐 종류와 다르면 형식 오류 |
| `request_id` | O | 영문·숫자·`. _ : -`, 1~128자. 결과에 그대로 붙는다 |
| `model` | O | 노드가 준비한 모델의 등록 이름. 영문·숫자·`. _ : / -`, 1~128자 |
| `expires_at` | O | UTC epoch 초, 0보다 큰 유한한 숫자. 받을 때 이미 지났으면 추론 없이 버린다 |
| `payload` | O | 종류별 (아래) |

- `reply_to`는 받아도 무시한다. 결과는 노드 설정의 공용 결과 큐 하나로만 간다.
- 형식 오류: 크기 상한(기본 256KB) 초과, 중첩 64단 초과, 중복 키, `NaN`·`Infinity`·범위 밖 숫자(유한하지 않은 실수, 64비트 밖 정수), UTF-8로 못 바꾸는 문자열(짝 없는 서로게이트 이스케이프 등).
- 크기·중첩 초과이거나 `request_id`를 못 읽으면(없음·형식 틀림·중복) 결과 없이 버린다. 그 밖의 형식 오류는 `BAD_REQUEST` 결과를 보낸다.

## Jeff 요청 `payload`

```json
{"input": {"merchant_or_payee": "명동칼국수", "amount": 9000, "direction": "OUT", "account_type": "CARD",
           "occurred_at": "2026-11-18T12:30"},
 "choices": [{"id": "slm", "text": "…"}, {"id": "ask", "text": "…"}],
 "instructions": "…",
 "options": {}}
```

| 칸 | 필수 | 값 |
|---|---|---|
| `input` | O | 판단할 상태 (비어 있지 않은 객체). 워커는 그대로 Jeff에 넘긴다 |
| `choices` | O | 순서 있는 목록. `id`는 영문·숫자·`. _ : -` 1~64자, 중복 없음. `text`는 문자열 또는 생략 |
| `instructions` | - | 지시문. 학습 때 문장을 그대로 쓴다 (문장 원본은 재혁이 준다) |
| `options` | - | 객체. 엔진이 받는 키만 쓴다. Jeff는 `orders`(1·2)뿐, 다른 키는 `BACKEND_ERROR` |

워커가 지키는 Jeff 규칙:
- `options`는 `orders`(1 또는 2)만 받는다. 2면 선택지 순서를 뒤집어 한 번 더 계산해 평균(시간 두 배). 다른 키는 `BACKEND_ERROR`.
- 선택지 수는 그 모델이 학습한 개수까지. 넘으면 `BAD_REQUEST`.
- 입력은 8192 토큰까지(Jeff 학습 길이). 넘으면 자르지 않고 `BAD_REQUEST`.

모델별 내용(`input` 칸·선택지 문장·지시문)과 문턱은 Jeff 담당이 AI 서버에 따로 준다. 워커는 프롬프트를 들고 있지 않다 (D1·D38). 고르기와 다음 호출 결정은 AI 서버가 한다.

## LLM 요청 `payload`

```json
{"messages": [{"role": "system", "content": "…"}, {"role": "user", "content": "…"}],
 "options": {"temperature": 0.2, "max_tokens": 512, "tools": […]}}
```

| 칸 | 필수 | 값 |
|---|---|---|
| `messages` | O | OpenAI 모양 목록. 각 항목에 `role` 문자열. 그 밖의 칸은 그대로 보존 |
| `options` | - | 객체. 거르지 않고 엔진에 넘긴다. 엔진이 거절하면 `BACKEND_ERROR`. `model`·`messages`·`stream` 키는 못 쓴다 |

`options`는 그 모델을 맡은 백엔드의 형식 그대로다. 워커는 형식을 바꿔 주지 않는다.
- OpenAI 호환(학교 Qwen·vLLM 서버 등): 요청 본문 칸 그대로. 예: `{"temperature": 0.2, "max_tokens": 512, "tools": […]}`
- Ollama: chat 인자 그대로. 예: `{"options": {"temperature": 0.2, "num_ctx": 4096}, "tools": […], "think": false}`

모델별 백엔드는 큐별 모델 목록과 함께 승현과 맞춘다 (DESIGN 7.8).

## 결과 (공용 결과 큐)

성공:
```json
{"v": 1, "request_id": "r-1", "ok": true, "node_id": "jh-pc", "model": "jeff-fintris",
 "result": {"probabilities": {"slm": 0.83, "ask": 0.17}},
 "error": null, "retryable": false, "expires_at": 1763380000.0}
```
LLM 성공이면 `result`는 엔진 응답 그대로다 (`tool_calls` 포함).

실패:
```json
{"v": 1, "request_id": "r-1", "ok": false, "node_id": "jh-pc", "model": null,
 "result": null, "error": {"code": "BAD_REQUEST"}, "retryable": false, "expires_at": null}
```
- `model`·`expires_at` 칸은 항상 있다. 확보하지 못했으면 `null`이다 (형식 오류 등).
- `request_id`를 못 읽은 형식 오류는 결과를 보내지 않는다 (받을 곳이 없음).

| 오류 코드 | 재시도 가능 | 뜻 |
|---|---|---|
| `BACKEND_UNAVAILABLE` | O | 엔진 꺼짐·종료·연결 끊김·GPU 메모리 부족 |
| `TIMEOUT` | O | 처리 중 기한 소진 |
| `MODEL_NOT_SERVED` | X | 이 노드에 없는 모델 |
| `BAD_REQUEST` | X | 형식 오류 |
| `BACKEND_ERROR` | X | 엔진이 거절한 옵션 등 |

재시도할지는 AI 서버가 정한다. 워커는 스스로 재시도하지 않는다.

## 승현과 맞출 것
- 칸 이름·위치 (`v`, `model` 위치 등), `request_id`·모델 이름 글자 범위와 길이
- 큐별 모델 목록, 요청·응답 크기 상한 (긴 LLM 응답·tools 정의)
- 기한의 시계 오차 허용치
