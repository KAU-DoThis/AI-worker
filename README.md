# AI-Worker

Fintris AI 서버가 시킨 모델 일을 대신 해 주는 프로그램이다. **요청 하나를 받으면 그 요청만 처리하고 결과를 돌려준다.**
무엇을 할지, 실패하면 다시 할지, 결과가 무슨 뜻인지는 정하지 않는다. 그건 AI 서버가 정한다.

- 상태 (2026-12-06): Jeff, LLM(vLLM·OpenAI 호환·Ollama·SHS Cluster), 웹 검색(SHS Search)까지 동작한다.
  - 실제 큐로 Jeff·vLLM·외부 OpenAI 호환 서버 왕복을 확인했다.
  - SHS Cluster·Search는 실제 큐에 가짜 서버를 붙여 확인했다. 실제 서버 시험은 승현 쪽에서 한다.
- 메시지 형식: `docs/MESSAGE_V1.md`. 검색 큐는 승현이 준 형식에 맞췄다 (D61).

## 한눈에 보기

```
                     ┌─ [Jeff 큐] ──→ 재혁 PC 워커 ─→ Jeff (재혁 GPU)
AI 서버 (AWS EC2) ───┼─ [LLM 큐]  ──→ 승현 PC 워커 ─┬→ 일반 LLM (승현 GPU)
   ↑                 │                              └→ 큰 모델 = SHS Cluster
   │                 └─ [검색 큐] ──→ 승현 PC 워커 ──→ 웹 검색 = SHS Search
   │                                      │
   └──────────── [결과 큐] ←──────────────┘  (모든 워커가 같은 결과 큐에 request_id를 붙여 넣는다)
```

- **워커는 AWS에 올리지 않는다.** 각자 PC에서 돌리고, 큐(AWS SQS)에 접속해서 일을 꺼내 간다. 밖에서 워커로 들어오는 연결은 없어서 PC에 포트를 열 필요가 없다.
- **어느 일을 할지는 node.yaml로 정한다.** 노드(워커 한 대)는 node.yaml에 적은 큐만 받고, 적은 모델만 띄운다. 재혁 PC는 Jeff 큐만, 승현 PC는 LLM 큐와 검색 큐만 적으면 된다.
- **어느 모델로 처리할지는 요청에 적힌 이름으로 정한다.** 요청의 `model`이 `default`면 일반 LLM, `big`이면 클러스터로 간다. 워커는 이름만 맞춰 보고 판단은 하지 않는다. 이름은 AI 서버와 node.yaml이 같아야 한다.
- **같은 큐를 여러 워커가 봐도 된다.** 큐가 요청을 나눠 주므로 워커를 늘리면 그만큼 나눠서 처리한다. 큐 사정으로 같은 요청이 드물게 두 번 올 수 있는데, 결과의 `request_id`로 거르는 건 AI 서버 몫이다.

## 처음 켜기 (승현 PC 예시: 일반 LLM + 클러스터 + 검색)

### 1. 받기

```bash
git clone https://github.com/KAU-DoThis/AI-worker.git
cd AI-worker
```

### 2. 가상 환경 만들기

워커는 **부모 프로세스 하나 + 모델마다 자식 프로세스 하나**로 돈다. 부모는 큐를 보고, 실제 일은 자식(= 엔진)이 한다.
엔진마다 필요한 라이브러리가 달라서 가상 환경을 따로 만든다. **쓰는 것만 만들면 된다.**

```bash
# 부모 (큐 연결). Python 3.11 이상
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[sqs]"
deactivate

# 원격 LLM 엔진: 이미 띄운 vLLM 서버(OpenAI 호환) + SHS Cluster
python -m venv .venv-llm
.venv-llm/bin/pip install -e ".[llm]"          # Windows: .venv-llm\Scripts\pip

# 검색 엔진: SHS Search (GPU 필요 없음)
python -m venv .venv-search
.venv-search/bin/pip install -e ".[shs-search]"
```

- 일반 LLM을 워커가 **직접** 띄우려면(따로 띄운 vLLM 서버 없이) `.venv-vllm`에 `pip install -e ".[vllm]"` (리눅스 전용)를 깔고 `backend: llm.vllm`을 쓴다. 아래 「설치」 참고.

### 3. node.yaml 쓰기

```bash
cp node.example.yaml node.yaml
cp .env.example .env
```

승현 PC라면 node.yaml은 이런 모양이다. `<...>`만 바꾸면 된다.

```yaml
node:
  id: shs-pc                       # 아무 이름. 로그에서 어느 노드인지 구분용

queues:
  - name: llm
    task: llm
    max_inflight: 4
    url: https://sqs.ap-northeast-2.amazonaws.com/<계정번호>/fintris-dev-slm-requests
    models: [default, big]         # 이 큐에서 받을 모델 이름 (AI 서버가 요청에 적는 이름)
  - name: search
    task: search
    max_inflight: 4
    url: https://sqs.ap-northeast-2.amazonaws.com/<계정번호>/fintris-dev-search-requests
    models: [web]                  # 검색 큐에는 하나만

result_queue:
  url: https://sqs.ap-northeast-2.amazonaws.com/<계정번호>/fintris-dev-agent-replies

aws:
  region: ap-northeast-2

timing:
  visibility_s: 60
  model_slot_wait_s: 1.0
  shutdown_grace_s: 30

models:
  - name: default                  # 일반 LLM = 승현 GPU에 띄운 vLLM 서버
    backend: llm.openai
    python: <AI-worker 폴더>/.venv-llm/bin/python
    base_url: http://localhost:8000/v1
    served_name: <vLLM 서버가 부르는 모델 이름>
    extra_body: {chat_template_kwargs: {enable_thinking: false}}
    max_concurrency: 4
  - name: big                      # 큰 모델 = SHS Cluster
    backend: llm.shs_cluster
    python: <AI-worker 폴더>/.venv-llm/bin/python
    base_url: http://cluster.shs
    served_name: <클러스터 모델 id>
    max_concurrency: 2
  - name: web                      # 웹 검색 = SHS Search
    backend: search.shs
    python: <AI-worker 폴더>/.venv-search/bin/python
    base_url: http://search.shs
    api_key_env: SHS_FETCH_API_KEY
    max_concurrency: 4
```

- `python:`은 그 엔진 가상 환경의 python 경로다. Windows면 `.venv-llm\Scripts\python.exe`.
- 칸마다 자세한 뜻은 `node.example.yaml` 주석과 아래 「SHS Cluster 연결」·「SHS Search 연결」에 있다.
- 클러스터 모델 id는 `curl http://cluster.shs/api/catalog/executors/llm_generate`의 `models[].id`로 확인한다.

### 4. .env 쓰기 (비밀값)

```bash
AWS_PROFILE=<이 PC의 큐 권한이 있는 AWS 프로필 이름>
AWS_REGION=ap-northeast-2
SHS_FETCH_API_KEY=<검색 서버 /fetch 키>
```

- 키 값은 `.env`에만 적는다. node.yaml에는 `api_key_env: SHS_FETCH_API_KEY`처럼 **이름만** 적는다 (값을 적으면 설정 오류).
- `node.yaml`과 `.env`는 커밋하지 않는다 (`.gitignore`에 들어 있음).
- AWS 프로필에는 받는 큐의 받기·지우기·보이지 않는 시간 연장 권한(`ReceiveMessage`·`DeleteMessage`·`ChangeMessageVisibility`)과 결과 큐 보내기 권한(`SendMessage`)이 있어야 한다.

### 5. 켜기

```bash
.venv/bin/python -m ai_worker --config node.yaml       # Windows: .venv\Scripts\python -m ai_worker --config node.yaml
```

- `.env`는 node.yaml 옆에서 읽는다. 다른 곳이면 `--env path/to/.env`.
- 로그에 `engine_ready model=default` · `model=big` · `model=web`이 찍히면 그 모델의 큐를 받기 시작한다.
- 엔진 하나가 실패해도 나머지는 돈다. 그 모델만 받지 않는다. 전부 실패해도 워커는 켜진 채 기다린다 (D57).
- 끄기: Ctrl+C (리눅스는 SIGTERM도). 처리 중인 요청을 최대 30초 기다린 뒤 끈다. 두 번 누르면 바로 끈다.

### 6. 잘 되는지 확인

다른 터미널에서 큐에 요청 하나를 넣고 결과를 기다린다.

```bash
.venv/bin/python examples/send_one.py --config node.yaml llm "안녕이라고만 답해"
.venv/bin/python examples/send_one.py --config node.yaml search "청년 적금 가입 조건"
.venv/bin/python examples/send_one.py --config node.yaml fetch "https://www.python.org/"
.venv/bin/python examples/send_one.py --config node.yaml jeff "명동칼국수"      # Jeff 노드
```

- `받음: ...초`와 결과 JSON이 나오면 성공이다 (`"ok": true`).
- `llm`은 그 큐의 **`models` 첫 번째 이름**으로 보낸다. 클러스터(`big`)를 시험하려면 잠깐 `models: [big, default]`로 순서를 바꾼다.
- 같은 결과 큐를 AI 서버도 보고 있으면 AI 서버가 결과를 먼저 가져갈 수 있다. 시험은 AI 서버를 끈 상태에서 한다.

## 업데이트

워커는 자동 배포가 없다. 각자 PC에서 이렇게 한다.

```bash
git pull
.venv-llm/bin/pip install -e ".[llm]"      # pyproject.toml이 바뀌었을 때만, 쓰는 가상 환경마다
# 워커 끄고(Ctrl+C) 다시 켜기
```

## 자주 보는 문제

| 증상 | 원인 · 할 일 |
|---|---|
| 로그에 `receive_failed reason=AccessDenied`가 계속 | AWS 프로필에 그 큐 권한이 없다. `.env`의 `AWS_PROFILE` 확인 |
| 켜지자마자 설정 오류 `models.web.api_key_env.missing` | `.env`에 `SHS_FETCH_API_KEY` 값이 없다 |
| 설정 오류 `queues[i].models.search_needs_one` | 검색 큐 `models`에 둘 이상 적었다. 하나만 |
| `engine_ready` 대신 `engine_start_failed` (`reason=engine_not_installed`) | 엔진 가상 환경 경로(`python:`)가 틀렸거나 그 가상 환경에 라이브러리가 없다. 그 가상 환경에서 `pip install -e ".[...]"` 다시 |
| 결과가 `UNSUPPORTED_MODEL` | 요청의 `model` 이름이 node.yaml `models`에 없다. AI 서버와 이름을 맞춘다 |
| 결과가 `MODEL_UNAVAILABLE` | vLLM 서버·클러스터·검색 서버가 꺼져 있거나 연결이 안 된다 (워커는 켤 때 확인하지 않는다) |
| 결과가 `BACKEND_UNAVAILABLE` (로그 `http_429`) | 원격 서버 동시 요청 한도 초과. `max_concurrency`를 줄인다 |

- 엔진이 죽어도 워커가 스스로 다시 켜지 않는다 (D50). 다시 켜려면 워커를 다시 실행한다.
- 실패한 요청을 다시 보낼지는 AI 서버가 정한다. 워커는 `retryable`로 사실만 알린다.

## 백엔드 종류 (`backend:`)

| 백엔드 | 하는 일 | OS |
|---|---|---|
| `jeff.local` | Jeff를 엔진 안에서 직접 추론 (선택지별 확률) | 리눅스·WSL에서 확인 |
| `llm.vllm` | vLLM을 엔진 안에서 직접 추론 (서버·포트 없음) | 리눅스 전용 |
| `llm.openai` | OpenAI 호환 원격 서버 호출 (따로 띄운 vLLM 서버, 외부 OpenAI 호환 서버 등) | 윈도우·리눅스 |
| `llm.ollama` | Ollama 호출 (개발·시험용) | 윈도우·리눅스 |
| `llm.shs_cluster` | SHS Cluster(큰 모델)에 작업 등록 → 결과 조회. 한 번짜리 대화만, 도구 없음 (D59) | 윈도우·리눅스 |
| `search.shs` | SHS Search 웹 검색·본문 수집. 검색 큐 전용 (D60·D61) | 윈도우·리눅스 |

용어: **노드**(워커 한 대) / **백엔드**(엔진 종류) / **엔진**(모델마다 뜨는 자식 프로세스) / **모델**(요청이 부르는 이름. 검색 엔진도 같은 이름표로 부른다).

## 설치 (엔진별 전체)

가상 환경은 **부모 하나 + 쓰는 엔진마다 하나씩** 따로 만든다. Jeff와 vLLM은 torch 버전이 부딪칠 수 있어서다.

```bash
python -m venv .venv           # 부모: 큐 연결 (Python 3.11 이상)
pip install -e ".[sqs]"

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

- 각 가상 환경을 활성화한 뒤 그 줄의 `pip install`을 실행한다.
- Jeff 환경의 torch는 Jeff가 고정한 `torch==2.14.0`과 같은 버전으로 깐다 (다르면 pip가 CPU용으로 바꿔 깐다).
- `.[jeff]`는 Jeff 라이브러리를 GitHub(firelex/jeff)의 고정 커밋에서 받는다. git이 필요하다.
- 외부 OpenAI 호환 서버는 키마다 동시 요청 한도가 있을 수 있다. 같은 키를 쓰는 노드 수까지 생각해 `max_concurrency`를 정한다.

## 코드 구조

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
