# AI-Worker

Fintris의 모델 노드. **요청을 넣으면 그 요청만 한다.**
요청 큐에서 꺼내서, 요청에 적힌 모델과 옵션으로 직접 추론하고, request_id를 붙여 공용 결과 큐로 돌려준다.
세션·판단·재시도·결과 해석은 하지 않는다 (AI 서버 몫).

- 상태 (2026-12-06): Jeff·vLLM 자체 추론, 원격 LLM(OpenAI 호환·Ollama·SHS Cluster), 웹 검색(SHS Search), SQS 큐 연결까지 동작. 실제 큐로 Jeff·vLLM·외부 OpenAI 호환 서버 왕복 확인. SHS Cluster·Search는 실제 큐 + 가짜 서버로 확인 (실제 서버는 승현 쪽에서 시험).
- 메시지 형식: AI 서버 프로토콜에 맞췄다. 같은 요청의 결과 재전송만 남았다 (`docs/MESSAGE_V1.md`). 검색 큐 형식은 승현이 준 형식에 맞췄다 (D61).

## 구조

| 폴더 | 맡는 일 |
|---|---|
| `ai_worker/core/runtime/node.py` | **WorkerNode = 노드 그 자체.** 켜기·돌리기·끄기 지휘 |
| `ai_worker/core/` | 큐 루프, 요청 실행, 슬롯, 모델·엔진 상태. 외부 라이브러리를 쓰지 않는다 |
| `ai_worker/host/` | 엔진(자식 프로세스) 실행·통신 |
| `ai_worker/inference/` | 백엔드: Jeff, vLLM, Ollama, OpenAI 호환, SHS Cluster, SHS Search. 엔진(자식) 안에서만 실행 |
| `ai_worker/transport/` | 큐(SQS) 받기·보내기 |
| `ai_worker/contracts/` | 패키지 사이의 약속 (인터페이스만) |
| `ai_worker/schemas/` | 요청·결과 모양, 오류 코드, 메시지 형식 변환 |
| `ai_worker/config/` | node.yaml·.env 읽기·검증 |
| `ai_worker/observability/` | 로그 규칙 (금융 데이터 안 남김) |
| `examples/send_one.py` | 큐에 요청 하나를 넣어 왕복 확인 (개발용) |
| `tests/` | fakes(가짜 부품) · architecture(구조 규칙 검사) · unit · integration |
| `docs/` | `DESIGN.md`(설계 기준) · `DECISIONS.md`(결정 기록) · `MESSAGE_V1.md`(큐 메시지 형식) |

용어: **노드**(워커 프로세스) / **백엔드**(엔진 종류) / **엔진**(실행 중인 자식 프로세스) / **모델**(요청이 부르는 이름. 검색 엔진도 같은 이름표로 부른다).

| 백엔드 (`backend:`) | 하는 일 | OS |
|---|---|---|
| `jeff.local` | Jeff를 엔진 안에서 직접 추론 (선택지별 확률) | 리눅스·WSL에서 확인 |
| `llm.vllm` | vLLM을 엔진 안에서 직접 추론 (서버·포트 없음) | 리눅스 전용 |
| `llm.openai` | OpenAI 호환 원격 서버 호출 (외부 OpenAI 호환 서버, 따로 띄운 vLLM 서버 등) | 윈도우·리눅스 |
| `llm.ollama` | Ollama 호출 (개발·시험용) | 윈도우·리눅스 |
| `llm.shs_cluster` | SHS Cluster(큰 모델)에 작업 등록 → 결과 조회. 한 번짜리 대화만, 도구 없음 (D59) | 윈도우·리눅스 |
| `search.shs` | SHS Search 웹 검색·본문 수집. 검색 큐 전용 (D60·D61) | 윈도우·리눅스 |

## 설치

필요한 것만 골라 설치한다. 가상 환경은 **부모 하나 + 쓰는 엔진마다 하나씩** 따로 만든다. Jeff와 vLLM은 torch 버전이 부딪칠 수 있어서다.

부모 프로세스 (큐 연결, Python 3.11 이상):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   /   Linux: source .venv/bin/activate
pip install -e ".[sqs]"
```

엔진 환경 (가진 엔진만. 각각 새 가상 환경을 만들고 활성화한 뒤 설치):

```bash
python -m venv .venv-llm       # 원격 LLM: OpenAI 호환 + Ollama + SHS Cluster
pip install -e ".[llm]"

python -m venv .venv-vllm      # vLLM 직접 실행 (리눅스 전용, vllm==0.34.0 고정)
pip install -e ".[vllm]"

python -m venv .venv-search    # 웹 검색: SHS Search (httpx 하나, GPU 필요 없음)
pip install -e ".[shs-search]"

python3.12 -m venv .venv-jeff  # Jeff (Python 3.12 이상)
# CUDA용 torch 2.14.0을 먼저: https://pytorch.org 에서 자기 CUDA 버전 명령
pip install -e ".[jeff]"
```

- Jeff만 / LLM만 / 둘 다 — 깐 엔진만 node.yaml에 적으면 된다. 적힌 엔진이 시작에 실패하면 그 큐만 받지 않고 나머지는 돈다(전부 실패해도 노드는 켜진 채 기다린다).
- Jeff 환경의 torch는 Jeff가 고정한 `torch==2.14.0`과 같은 버전으로 깐다 (다르면 pip가 CPU용으로 바꿔 깐다).
- `.[jeff]`는 Jeff 라이브러리를 GitHub(firelex/jeff)의 고정 커밋에서 받는다. git이 필요하다.

## 설정

```bash
cp node.example.yaml node.yaml   # 이 노드가 볼 큐·가진 모델·엔진 가상 환경 경로
cp .env.example .env             # 비밀값 (AWS_PROFILE, API 키)
```

- `node.yaml`, `.env`는 커밋하지 않는다.
- 키 값은 `.env`에만 적는다. node.yaml에는 `api_key_env: LLM_API_KEY`처럼 **이름만** 적는다 (값을 적으면 설정 오류).
- 큐에 적은 모델 중 하나라도 준비되면 그 큐를 받는다. 하나도 없으면 켜진 채 기다린다 (DESIGN 7.8, D57).

## 실행

```bash
python -m ai_worker --config node.yaml            # .env는 node.yaml 옆에서 읽는다
python -m ai_worker --config node.yaml --env path/to/.env
```

- 엔진을 다 올린 뒤(준비 알림) 그 엔진의 큐를 받기 시작한다.
- 끄기: Ctrl+C (리눅스는 SIGTERM도). 새로 받기를 멈추고, 처리 중인 요청을 최대 `shutdown_grace_s`(30초) 기다린 뒤 엔진을 끈다(엔진 끄기도 최대 30초). 두 번 누르면 기다리지 않고 끝낸다.
- 왕복 확인: `python examples/send_one.py --config node.yaml jeff "명동칼국수"` / `... llm "안녕이라고만 답해"`

## 운영할 때 지킬 것

- **노드마다 자기 큐 권한이 있는 AWS 계정**을 쓴다. 권한이 없으면 로그에 `receive_failed reason=AccessDenied`가 계속 찍힌다.
- **외부 OpenAI 호환 서버**는 키마다 동시 요청 한도가 있을 수 있다. 한도에 맞춰 `max_concurrency`를 정하고, 같은 키를 쓰는 노드 수도 함께 고려한다(시험한 서버는 동시 2개, 키를 쓰는 노드 하나). 넘으면 `BACKEND_UNAVAILABLE`(로그 `reason=http_429`).
- **엔진이 죽어도 워커는 스스로 다시 켜지 않는다** (D50). 그 큐만 받지 않는다. 다시 켜려면 노드를 다시 실행한다.
- 실패한 요청을 다시 보낼지는 AI 서버가 정한다. 워커는 `retryable`로 사실만 알린다.

## SHS Cluster 연결 (큰 모델, `llm.shs_cluster`)

큰 LLM은 이 노드의 GPU가 아니라 SHS Cluster에서 돈다. 워커는 LLM 큐에서 요청을 꺼내 클러스터에 넘기고, 받은 결과를 공용 결과 큐로 돌려준다.
AI 서버 쪽은 바뀌는 게 없다. 요청의 `model`에 클러스터용 이름(예: `big`)을 적으면 그 모델을 가진 노드가 처리한다.

```
AI 서버 → [LLM 큐] → 워커(부모) → 엔진(자식, llm.shs_cluster) ──① 작업 등록──→ SHS Cluster
                                                            ←─② 결과 조회 반복─┘
AI 서버 ← [결과 큐] ← 워커(부모) ← 표준 결과 {content, tool_calls, finish_reason, structured_output}
```

기준은 팀 노션 「API 명세서」의 SHS Cluster 절이다. OpenAI 호환 API가 아니어서 `llm.openai`로는 붙지 않는다.

| 단계 | 클러스터 API | 워커가 하는 일 |
|---|---|---|
| ① 작업 등록 | `POST {base_url}/api/tasks` | `{task_type: "llm_generate", payload: {...}}`를 보내고 응답의 `id`를 받는다 |
| ② 결과 조회 | `GET {base_url}/api/tasks/{id}` | `poll_interval_s`마다 다시 묻는다. `status`가 `completed`면 `result_json.response`를 꺼낸다 |

### 설치

`.venv-llm`(`pip install -e ".[llm]"`)에 같이 들어 있다. 클러스터만 쓰는 노드는 `pip install -e ".[shs-cluster]"`만 깔아도 된다 (httpx 하나). GPU는 필요 없다.

### node.yaml

```yaml
queues:
  - name: llm
    task: llm
    url: <LLM 요청 큐 주소>
    models: [big]                  # AI 서버가 요청에 적는 이름

models:
  - name: big                      # 위 큐의 models와 같은 이름
    backend: llm.shs_cluster
    python: <.venv-llm의 python 경로>
    base_url: http://cluster.shs   # 클러스터 주소 (끝의 / 는 있어도 된다)
    served_name: gemma4:e4b        # 클러스터 모델 id = GET /api/catalog/executors/llm_generate 의 models[].id
    keep_alive: 5m                 # (선택) 클러스터에 그대로 넘긴다
    poll_interval_s: 0.5           # (선택) 결과 조회 간격, 0 초과 10 이하. 기본 0.5
    features: [json_schema]        # (선택) 아래 '구조화 출력' 참고. 안 적으면 꺼짐
    max_concurrency: 2             # 이 노드가 클러스터에 동시에 맡기는 작업 수
```

- 요청의 `model`(`big`)은 클러스터에 보낼 때 `served_name`(`gemma4:e4b`)으로 바뀐다. 클러스터 모델이 바뀌면 node.yaml의 `served_name`만 고치면 된다.
- 인증 칸은 없다 (명세에 없음). `api_key_env`는 적지 않는다 (적고 키 값이 없으면 노드가 켜지지 않고, 적어도 클러스터에는 보내지 않는다).

### 요청이 클러스터 요청으로 바뀌는 방식

| AI 서버 요청 (`llm.chat`) | 클러스터 `payload` |
|---|---|
| `model` | `model` = node.yaml의 `served_name` |
| `messages`의 `system` 내용 (있으면) | `system` |
| `messages`의 `user` 내용 | `prompt` |
| `options.temperature` · `options.top_p` · `options.max_tokens` | 같은 이름 그대로 |
| `response_format` 없음 / 있음 | `format: "text"` / `format: "json"` |
| node.yaml의 `keep_alive` | `keep_alive` |

클러스터는 `system` 한 줄과 `prompt` 한 줄만 받는다. 워커는 **모양만 바꾸고 내용은 바꾸지 않는다** (D55). 그래서:

| 요청 | 처리 |
|---|---|
| `[user]` 또는 `[system, user]` 한 번짜리 | 넘긴다 |
| 여러 번 오간 대화 (assistant·tool 메시지가 있음, system이 둘 등) | 이어 붙이지 않고 `UNSUPPORTED_FEATURE`. 이어 붙이면 워커가 대화 내용을 바꾸는 셈이다 |
| `tools`가 있는 요청 (도구 호출) | `UNSUPPORTED_FEATURE`. 클러스터에 도구 칸이 없다. 설정으로도 켤 수 없다 |
| `response_format` (구조화 출력) | `features`에 `json_schema`가 없으면 `UNSUPPORTED_FEATURE` |

**지금 명세로는 초불이 채팅(대화 기록·도구 호출·계획 판단)은 클러스터로 못 보낸다.** 분류처럼 한 번 묻고 답하는 요청만 된다. 클러스터에 OpenAI 방식 입구(`/v1/chat/completions`)가 생기면 `llm.openai` 백엔드로 바꿔 대화·도구까지 넘길 수 있다.

### 구조화 출력 (`features: [json_schema]`)

클러스터에는 JSON Schema를 넘길 칸이 없고 `format: "json"`(JSON으로 답하라)만 있다. 그래서 기본은 꺼져 있다.
노드가 `features: [json_schema]`를 적으면:

- `response_format`이 있는 요청을 `format: "json"`으로 보낸다. 스키마 자체는 클러스터에 가지 않는다 (모델이 따를 형식은 AI 서버가 프롬프트에 적는다).
- 클러스터의 `response`(문자열)를 JSON 객체로 풀어 `structured_output`에 담는다. 객체가 아니거나 못 풀면 `INFERENCE_FAILED`(로그 `bad_output`).
- 스키마에 맞는지는 워커가 아니라 AI 서버가 검사한다.

### 결과

완료되면 결과 큐에 표준 결과를 보낸다.

```json
{"content": "<클러스터 response>", "tool_calls": [], "finish_reason": "stop", "structured_output": null}
```

- 구조화 출력이면 `content: null`, `structured_output: {...}`.
- 클러스터는 생성이 길이 한도에서 끊겼는지 알려 주지 않는다. 완료된 응답은 항상 `finish_reason: "stop"`이다.

### 실패할 때

| 상황 | 결과 큐 `error.code` | `retryable` | 로그 `reason` |
|---|---|---|---|
| 여러 번 오간 대화 / 도구 / 꺼진 구조화 출력 | `UNSUPPORTED_FEATURE` | false | `multi_turn` · `feature_not_supported` |
| 클러스터에 연결 안 됨 | `MODEL_UNAVAILABLE` | true | `connection` |
| HTTP 408·429·5xx | `MODEL_UNAVAILABLE` | true | `http_503` 등 |
| 그 밖의 HTTP 오류 (4xx) | `INFERENCE_FAILED` | false | `http_400` 등 |
| 작업 상태가 `failed`·`error`·`cancelled`·`canceled` | `INFERENCE_FAILED` | false | `task_failed` |
| 등록·조회 응답에 `id`가 없거나 다름, 모르는 상태, `response`가 문자열 아님 | `INFERENCE_FAILED` | false | `bad_response` |
| `response`가 빈 문자열, 구조화 출력인데 JSON 객체가 아님 | `INFERENCE_FAILED` | false | `bad_output` |
| 요청 기한 안에 `completed`가 안 옴 | `EXPIRED_REQUEST` | false | — |
| node.yaml에 없는 모델 이름 | `UNSUPPORTED_MODEL` | false | — |

- 작업 번호가 없거나 등록 때 받은 번호와 다른 조회 응답은 쓰지 않는다. 다른 요청의 결과가 섞이지 않게 하기 위해서다 (숫자 `109`와 글자 `"109"`도 다른 번호로 본다).
- 기다리는 상태로 보는 것은 `pending`·`queued`·`assigned`·`running`뿐이다. 그 밖의 상태는 추측해서 기다리지 않고 실패로 답한다.
- 클러스터에는 작업 취소 API가 없다. 기한이 지나면 워커는 그 요청만 실패로 답하고 조회를 멈추지만, 클러스터는 작업을 계속 돌 수 있다. 엔진은 막히지 않고 다음 요청을 받는다 (D58).
- 워커는 재시도하지 않는다. 다시 보낼지는 AI 서버가 `retryable`을 보고 정한다.

### 시험

- 워커 테스트: `tests/unit/test_shs_cluster_backend.py`(가짜 HTTP), `tests/integration/test_shs_cluster_child.py`(실제 자식 프로세스 + 로컬 가짜 클러스터 서버).
- 실제 클러스터 시험 (클러스터에 닿는 노드에서):
  1. `curl http://cluster.shs/api/catalog/executors/llm_generate` 로 모델 `id`와 `available: true` 확인
  2. 위 node.yaml의 `served_name`에 그 `id`를 적고 `python -m ai_worker --config node.yaml` → 로그에 `engine_ready model=big`
  3. `python examples/send_one.py --config node.yaml llm "안녕이라고만 답해"` → 결과 큐에 `ok: true`
- 명세에 '설명용 예시'·'확인 필요'로 적힌 것은 실제 서버로 확인한다: 등록 응답의 전체 칸과 HTTP 상태 코드, 실패 상태의 이름. 다르면 `ai_worker/inference/llm/shs_cluster_backend.py`의 `WAITING`·`FAILED`를 맞춘다.
- 워커가 켜질 때 클러스터가 살아 있는지는 확인하지 않는다. 클러스터가 꺼져 있어도 엔진은 '준비'로 보이고, 요청이 오면 `MODEL_UNAVAILABLE`로 답한다.

## SHS Search 연결 (웹 검색·본문 수집, `search.shs`)

웹 검색은 승현 쪽 검색 서버(SHS Search)가 한다. 워커는 **검색 큐**에서 요청을 꺼내 검색 서버에 넘기고, 결과를 승현 형식으로 맞춰 공용 결과 큐로 돌려준다.

```
AI 서버 → [검색 큐] → 워커(부모) → 엔진(자식, search.shs) ── GET /search ──→ SHS Search
                                                          ── POST /fetch ─→  (본문 수집, 키 필요)
AI 서버 ← [결과 큐] ← 워커(부모) ← 승현 형식 결과 (request_id를 붙여서)
```

기준은 두 가지다.
- **큐 메시지(요청·결과) 모양**: 승현이 정한 검색 큐 형식 (12/06, D61)
- **검색 서버 API**: 팀 노션 「API 명세서」의 SHS Search 절

### 설치

```bash
python -m venv .venv-search
pip install -e ".[shs-search]"     # httpx 하나. GPU 필요 없음
```

### node.yaml

```yaml
queues:
  - name: search
    task: search                   # 검색 큐는 search
    url: <검색 요청 큐 주소>          # dev: fintris-dev-search-requests
    models: [web]                  # 검색 엔진 하나만 (아래 모델 이름)

models:
  - name: web                      # 위 큐의 models와 같은 이름
    backend: search.shs
    python: <.venv-search의 python 경로>
    base_url: http://search.shs    # 검색 서버 주소 (끝의 / 는 있어도 된다)
    api_key_env: SHS_FETCH_API_KEY # 본문 수집 키의 '이름'. 값은 .env에
    max_concurrency: 4             # 이 노드가 검색 서버에 동시에 보내는 요청 수
```

```bash
# .env
SHS_FETCH_API_KEY=<승현이 준 키>
```

- **검색 요청에는 `model` 칸이 없다.** 워커는 검색 큐의 `models`에 적힌 검색 엔진을 쓴다. 그래서 검색 큐에는 모델을 **하나만** 적는다 (둘 이상이면 설정 오류 `queues[i].models.search_needs_one`).
- `api_key_env`를 적었는데 `.env`·환경 변수에 값이 없으면 노드가 켜지지 않는다 (`models.web.api_key_env.missing`).
- `api_key_env`를 안 적으면 웹 검색만 된다. 본문 수집 요청은 검색 서버에 보내지 않고 `INFERENCE_FAILED`(로그 `no_api_key`)로 답한다.
- 키는 본문 수집(`/fetch`)에만 `X-API-Key` 헤더로 보낸다. 명세상 웹 검색(`/search`)은 키가 필요 없어서 보내지 않는다.

### 요청 (검색 큐)

겉봉투(`version`·`request_id`·`reply_to`·`expires_at`)는 LLM·Jeff 요청과 같다. `payload`에는 칸이 **하나뿐**이다.

| `task` | `payload` | 하는 일 | 검색 서버 API |
|---|---|---|---|
| `web.search` | `{"query": "<검색어>"}` | 웹 검색 | `GET /search?q=<검색어>&format=json` |
| `web.fetch` | `{"url": "<주소>"}` | 웹페이지 본문 수집 | `POST /fetch {"url": "<주소>"}` |

```json
{"version": 1, "request_id": "550e8400-e29b-41d4-a716-446655440001", "task": "web.search",
 "payload": {"query": "청년 적금 가입 조건"},
 "reply_to": "<결과 큐 주소>", "expires_at": 1893456000}
{"version": 1, "request_id": "550e8400-e29b-41d4-a716-446655440002", "task": "web.fetch",
 "payload": {"url": "https://example.com/article"},
 "reply_to": "<결과 큐 주소>", "expires_at": 1893456000}
```

- `query`·`url`은 비지 않은 글자여야 한다. 그 밖의 칸(`model`, `language`, `max_chars`, 여러 주소 등)이 있으면 `INVALID_PAYLOAD`.
- **워커는 칸 종류만 본다.** 검색어 길이, 주소 모양, 막아야 할 내부망 주소 같은 값 판단은 검색 서버가 한다 (명세: 막힌 주소 403). 본문 수집 주소는 워커가 직접 접속하지 않고 JSON 값으로 검색 서버에 넘긴다.
- 검색 언어·페이지·결과 글자 수 같은 선택 칸은 보내지 않는다. 검색 서버 기본값을 쓴다 (본문은 기본 markdown, 최대 30000자).

### 결과

**웹 검색** (`web.search`)

```json
{"version": 1, "request_id": "550e8400-e29b-41d4-a716-446655440001", "ok": true, "error": null,
 "result": {"results": [{"url": "https://example.com/savings", "title": "청년 적금 가입 안내",
                         "snippet": "청년 대상 적금 상품의 가입 조건 안내", "source": "example.com"}]}}
```

| 결과 칸 | 어디서 오나 |
|---|---|
| `url`, `title` | 검색 서버 `results[]`의 같은 칸 그대로 |
| `snippet` | 검색 서버 `results[].content` (요약문). 서버가 `null`을 주면 `null` |
| `source` | 출처 사이트 이름 = 결과 `url`의 호스트 이름 그대로 (예: `https://www.bank.co.kr/a` → `www.bank.co.kr`, `www.`도 그대로) |

- 검색 서버가 준 순서와 개수 그대로다. 워커가 고르거나 줄이지 않는다 (어느 사이트 결과든 다 넘긴다). 결과가 없으면 `{"results": []}`.
- 검색 서버의 다른 칸(`score`, `engines`, `publishedDate`, `unresponsive_engines` 등)은 승현 형식에 없어서 넣지 않는다.

**본문 수집** (`web.fetch`)

```json
{"version": 1, "request_id": "550e8400-e29b-41d4-a716-446655440002", "ok": true, "error": null,
 "result": {"requested_url": "https://example.com/article", "url": "https://example.com/article",
            "title": "청년 적금 안내", "content": "웹페이지에서 추출한 본문 내용"}}
```

- 검색 서버 `/fetch` 응답에서 네 칸만 그대로 옮긴다. `title`은 서버가 `null`을 주면 `null`이다.
- 칸이 아예 없으면 `null`로 채우지 않고 `INFERENCE_FAILED`로 답한다. 없는 값을 지어내지 않는다 (검색 항목의 `content`도 같음).
- 검색 서버가 `success: false`(본문을 못 가져옴)를 주면 실패로 답한다:

```json
{"version": 1, "request_id": "550e8400-e29b-41d4-a716-446655440001", "ok": false, "result": null,
 "error": {"code": "PAGE_UNAVAILABLE", "message": "Failed to retrieve the page.", "retryable": true}}
```

- 결과가 결과 큐 상한(기본 256KB)을 넘으면 `INFERENCE_FAILED`. 검색 서버 응답은 200KB까지만 받는다 (한글 본문 3만 자 ≈ 90KB).

### 실패할 때

| 상황 | 결과 큐 `error.code` | `retryable` | 로그 `reason` |
|---|---|---|---|
| 본문 수집 실패 (검색 서버가 `success: false`) | `PAGE_UNAVAILABLE` | **true** | `page_unavailable` |
| 형식 오류 (`query`·`url` 없음·빈 글자·글자 아님, 모르는 칸) | `INVALID_PAYLOAD` | false | — |
| 검색 큐에 `llm.chat` 등 다른 작업 | `UNSUPPORTED_TASK` | false | — |
| 검색 서버에 연결 안 됨 | `MODEL_UNAVAILABLE` | true | `connection` |
| HTTP 408·429·5xx | `MODEL_UNAVAILABLE` | true | `http_503` 등 |
| HTTP 401 (키 없음·틀림), 403 (막힌 주소), 그 밖의 4xx | `INFERENCE_FAILED` | false | `http_401` · `http_403` 등 |
| 본문 수집인데 설정에 키가 없음 | `INFERENCE_FAILED` | false | `no_api_key` |
| 검색 서버 응답 모양이 다름 (`results`가 목록 아님, 항목에 `url`·`title` 글자나 `content` 칸이 없음, `success` 없음, 본문 네 칸 중 빠진 칸, 본문이 글자 아님 등) | `INFERENCE_FAILED` | false | `bad_response` |
| 응답이 너무 큼 | `INFERENCE_FAILED` | false | `response_too_large` |
| 요청 기한 안에 응답이 안 옴 | `EXPIRED_REQUEST` | false | — |

- 검색 서버에는 취소 API가 없다. 기한이 지나면 그 요청만 실패로 답하고, 엔진은 막히지 않고 다음 요청을 받는다 (원격 규칙, D58).
- 워커는 재시도하지 않는다. 다시 보낼지는 AI 서버가 `retryable`을 보고 정한다. 검색어·주소·검색 결과·키는 로그에 남기지 않는다 (원칙 17).
- 워커가 켜질 때 검색 서버가 살아 있는지(`/fetch/health`)는 확인하지 않는다. 꺼져 있으면 요청이 왔을 때 `MODEL_UNAVAILABLE`로 답한다 (클러스터와 같음).

### 승현과 확인할 것
- `PAGE_UNAVAILABLE`을 `success: false` 말고도 쓰는지 (막힌 주소 403, 검색 실패 등). 지금은 `success: false`만.

### 시험

- 워커 테스트: `tests/unit/test_search_codec.py`(메시지, 승현 예시 그대로), `tests/unit/test_shs_search_backend.py`(가짜 HTTP), `tests/integration/test_shs_search_child.py`(실제 자식 프로세스 + 로컬 가짜 검색 서버).
- 실제 검색 서버 시험 (검색 서버에 닿는 노드에서):
  1. `curl "http://search.shs/search?q=Python&format=json"` 와 `curl http://search.shs/fetch/health` 로 서버 확인
  2. 위 node.yaml·.env로 `python -m ai_worker --config node.yaml` → 로그에 `engine_ready model=web`
  3. `python examples/send_one.py --config node.yaml search "청년 적금 가입 조건"` → 결과 큐에 `ok: true`, `result.results`
  4. `python examples/send_one.py --config node.yaml fetch "https://www.python.org/"` → `result.content`
- 명세에서 '설명용 예시'라고 한 응답 칸이 실제와 다르면 `ai_worker/inference/search/shs_search_backend.py`의 응답 변환을 맞춘다.

## 로그

- 한 줄에 JSON 하나 (표준 에러 stderr). 허용한 칸만 남는다: request_id, 모델, 큐, 시간, 성공 여부, 오류 코드 등.
- **거래 내용·프롬프트·출력·키는 남기지 않는다** (원칙 17).
- 실패 원인은 `reason` 칸에 허용 목록의 고정 코드로만 남는다 (예: `http_429`, `AccessDenied`, `exited`). 목록 밖이면 `aws_other`나 예외 종류 이름 (D51).

## 테스트

```bash
pip install -e ".[dev]"
python -m pytest
```

GPU 시험은 환경 변수가 있을 때만 돈다 (리눅스·WSL):

| 변수 | 값 |
|---|---|
| `AIW_JEFF_PYTHON` · `AIW_JEFF_BASE` · `AIW_JEFF_ADAPTER` | Jeff 환경 python · 원본 모델 폴더 · 어댑터 폴더 |
| `AIW_VLLM_PYTHON` · `AIW_VLLM_MODEL` | vLLM 환경 python · 모델 폴더 (선택: `AIW_VLLM_GPU_UTIL`) |
