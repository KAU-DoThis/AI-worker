# AI-Worker

Fintris의 모델 노드. **요청을 넣으면 그 요청만 한다.**
요청 큐에서 꺼내서, 요청에 적힌 모델과 옵션으로 직접 추론하고, request_id를 붙여 공용 결과 큐로 돌려준다.
세션·판단·재시도·결과 해석은 하지 않는다 (AI 서버 몫).

- 상태 (2026-12-01): Jeff·vLLM 자체 추론, 원격 LLM(OpenAI 호환·Ollama), SQS 큐 3개 연결까지 동작. 실제 큐로 Jeff·vLLM·외부 OpenAI 호환 서버 왕복 확인.
- 메시지 형식: AI 서버 프로토콜에 맞췄다. 같은 요청의 결과 재전송만 남았다 (`docs/MESSAGE_V1.md`).

## 구조

| 폴더 | 맡는 일 |
|---|---|
| `ai_worker/core/runtime/node.py` | **WorkerNode = 노드 그 자체.** 켜기·돌리기·끄기 지휘 |
| `ai_worker/core/` | 큐 루프, 요청 실행, 슬롯, 모델·엔진 상태. 외부 라이브러리를 쓰지 않는다 |
| `ai_worker/host/` | 엔진(자식 프로세스) 실행·통신 |
| `ai_worker/inference/` | 백엔드: Jeff, vLLM, Ollama, OpenAI 호환. 엔진(자식) 안에서만 실행 |
| `ai_worker/transport/` | 큐(SQS) 받기·보내기 |
| `ai_worker/contracts/` | 패키지 사이의 약속 (인터페이스만) |
| `ai_worker/schemas/` | 요청·결과 모양, 오류 코드, 메시지 형식 변환 |
| `ai_worker/config/` | node.yaml·.env 읽기·검증 |
| `ai_worker/observability/` | 로그 규칙 (금융 데이터 안 남김) |
| `examples/send_one.py` | 큐에 요청 하나를 넣어 왕복 확인 (개발용) |
| `tests/` | fakes(가짜 부품) · architecture(구조 규칙 검사) · unit · integration |
| `docs/` | `DESIGN.md`(설계 기준) · `DECISIONS.md`(결정 기록) · `MESSAGE_V1.md`(큐 메시지 형식) |

용어: **노드**(워커 프로세스) / **백엔드**(엔진 종류) / **엔진**(실행 중인 자식 프로세스) / **모델**(요청이 부르는 이름).

| 백엔드 (`backend:`) | 하는 일 | OS |
|---|---|---|
| `jeff.local` | Jeff를 엔진 안에서 직접 추론 (선택지별 확률) | 리눅스·WSL에서 확인 |
| `llm.vllm` | vLLM을 엔진 안에서 직접 추론 (서버·포트 없음) | 리눅스 전용 |
| `llm.openai` | OpenAI 호환 원격 서버 호출 (외부 OpenAI 호환 서버, 따로 띄운 vLLM 서버 등) | 윈도우·리눅스 |
| `llm.ollama` | Ollama 호출 (개발·시험용) | 윈도우·리눅스 |
| `llm.shs_cluster` | SHS Cluster(큰 모델)에 작업 등록 → 결과 조회. 한 번짜리 대화만, 도구 없음 (D59) | 윈도우·리눅스 |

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
