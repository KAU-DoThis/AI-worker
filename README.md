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
python -m venv .venv-llm       # 원격 LLM: OpenAI 호환 + Ollama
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
