# AI-Worker

Fintris의 모델 노드. **요청을 넣으면 그 요청만 한다.**
요청 큐에서 꺼내서, 요청에 적힌 모델과 옵션으로 추론하고, request_id를 붙여 공용 결과 큐로 돌려준다. 세션·판단·결과 해석은 하지 않는다 (AI 서버 몫).

> 개발 중 (2026-11-28, 2단계: 계약·형식). 각 파일 맨 위 한 줄에 맡는 일과 구현 단계가 적혀 있다. 메시지 형식(잠정)은 `docs/MESSAGE_V1.md`.

테스트: `pip install -e ".[dev]"` 후 `python -m pytest`

## 구조

| 폴더 | 맡는 일 |
|---|---|
| `ai_worker/core/runtime/node.py` | **WorkerNode = 노드 그 자체.** 켜기·돌리기·끄기 지휘 |
| `ai_worker/core/` | 노드의 판단 흐름 (큐 루프, 요청 실행, 슬롯, 모델·엔진 상태). 외부 라이브러리를 쓰지 않는다 |
| `ai_worker/host/` | 엔진(자식 프로세스) 실행·통신, GPU 읽기 |
| `ai_worker/inference/` | 백엔드: Jeff, vLLM, Ollama, OpenAI 호환. 엔진 안에서만 실행 |
| `ai_worker/transport/` | 큐(SQS) 받기·보내기 |
| `ai_worker/contracts/` | 패키지 사이의 약속 (인터페이스만) |
| `ai_worker/schemas/` | 요청·결과 모양, 오류 코드, AI 서버 메시지 형식 변환 |
| `ai_worker/config/` | node.yaml 읽기·검증 |
| `ai_worker/observability/` | 로그 규칙 (금융 데이터 안 남김) |
| `tests/` | fakes(가짜 부품) · architecture(구조 규칙 검사) · unit · integration |
| `docs/` | `DESIGN.md`(설계 기준) · `DECISIONS.md`(결정 기록) |

용어: **노드**(워커 프로세스) / **백엔드**(엔진 종류) / **엔진**(실행 중인 자식 프로세스) / **모델**(요청이 부르는 이름). 자세한 규칙은 `docs/DESIGN.md`.

## 설치

파이썬 3.11. 필요한 것만 골라 설치한다.

가상 환경은 **부모 하나 + 쓰는 엔진마다 하나씩** 따로 만든다. 아래 명령을 한 환경에서 이어서 실행하지 않는다. Jeff와 vLLM은 torch 버전이 부딪칠 수 있다.

부모 프로세스 (큐 연결):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   /   Linux: source .venv/bin/activate
pip install -e ".[sqs]"
```

엔진 환경 (가진 엔진만, 각각 새 가상 환경을 만들고 활성화한 뒤 설치):

```bash
python -m venv .venv-llm     # LLM: OpenAI 호환 + Ollama
pip install -e ".[llm]"

python -m venv .venv-vllm    # vLLM 직접 실행 (리눅스 전용)
pip install -e ".[vllm]"

python3.12 -m venv .venv-jeff  # Jeff (Python 3.12 이상, CUDA용 torch 2.14.0을 먼저 설치)
pip install -e ".[jeff]"
```

- 엔진 환경의 python 경로(예: `.venv-jeff/bin/python`)는 node.yaml에 적는다.
- CUDA용 torch: https://pytorch.org 에서 자기 CUDA 버전에 맞는 명령으로 먼저 설치한다. Jeff 환경은 Jeff가 고정한 `torch==2.14.0`과 같은 버전으로 설치한다(다르면 pip가 CPU용으로 바꿔 깐다).
- `.[jeff]`는 Jeff 라이브러리를 GitHub(firelex/jeff)의 고정 커밋에서 받는다. git이 필요하다.

## 설정

```bash
cp node.example.yaml node.yaml   # 이 노드가 볼 큐·가진 모델
cp .env.example .env             # 비밀값
```

`node.yaml`, `.env`는 커밋하지 않는다.

## 실행

6단계(큐 연결)부터 가능. `python -m ai_worker --config node.yaml`
