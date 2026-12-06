# AI-Worker 설계 기준 (2026-11-26)

> 레포에 `docs/DESIGN.md`가 생기면 그쪽이 원본이고, 이 파일은 사본이다. 결정 이력은 `DECISIONS.md`.

## 0. 본질 (모든 판단의 기준)
**"요청을 넣으면 그 요청만 하면 된다."** 워커는 요청을 꺼내서, 적힌 대로 추론하고, 결과를 돌려준다. 판단하지 않는다.
- 무엇을 할지·포기할지·다시 할지는 요청하는 쪽(AI 서버)과 큐(인프라)가 정한다.
- 아래 모든 원칙·구조는 이 한 줄을 지키기 위한 것이다. 설계가 이 한 줄과 부딪히면 설계를 고친다.

**원문 핵심 (참고/01, 11/24 승현과의 대화 — 워커 정보의 출처)**
| 원문 | 설계에서 |
|---|---|
| "요청을 넣으면 그 요청만 하면 된다. 이게 중요." | 0절 본질, 원칙 6 |
| "세션 필요없고 요청에 있는걸 실행하고 돌려주면 됨. 컨텍스트 옵션 다 넣어주면 실행만" | 원칙 1·5 |
| "자체적으로 추론이 되어야 워커이다. 수백개가 있어도 추론이 안되면 의미없다" | D3, 자식 프로세스 직접 실행 |
| "jeff만 쓸지 llm만 쓸지 나눠서 설치 … 둘중 하나만 되도 할수있어야함" | 원칙 2, 5절 선택적 설치 |
| "윈도우 리눅스 다양한 환경에서 돌릴수있어야한다" | 원칙 3 |
| "vllm이면 오픈ai 쓰는데 오라마나 … 추상화를 하면 쉽다" | 원칙 4, inference/llm 어댑터 |
| "요청에 있는 모델을 읽어서 불러온다" (env가 아니라) | 원칙 5 |
| "클러스터링된 노드 … 워커를 노드로 생각했다. 노드들이 스펙이 다를수있다" | 원칙 7·13, 8절 미정 |
| "워커는 큐에서 가져오고 그 스키마를 가져와서 처리" / 스키마는 승현이 확정 | schemas/v1 잠정, 8절 |
| "김철수 … 워커에선 확률 분포를 주면 된다 … 평탄하면 llm" (판단은 승현 쪽) | JeffEngine.score, 결과 해석은 AI 서버 |
| "sqs 위쪽은 승현이 아래쪽은 내가" | 1절 경계 |

설계가 원문과 어긋나 보이면 원문(참고/01)을 다시 읽고 원문을 따른다.

## 1. 배경
- Fintris: 대학생 대상 자금 관리 앱. 돈을 목적별 '블록'으로 나누고, AI 에이전트 '초불이'가 먼저 제안한다.
- 구조: 앱 ↔ 백엔드(Spring) ↔ AI 서버(FastAPI) ↔ SQS ↔ **워커(모델 노드)**
- **AI 서버 (승현, SQS 위쪽)**: Job Manager, 서비스 핸들러, Agent 루프, Request Manager, Pending Manager, 중앙 ResultConsumer.
  - 모든 모델 호출(분류, Agent의 LLM 호출, 도구 호출 루프 포함)은 Request Manager → 요청 큐 → 워커 → 공용 결과 큐 → ResultConsumer가 request_id로 연결하는 경로를 탄다.
  - 세션, 프롬프트 작성, 결과 검증·해석, 도구 실행은 AI 서버가 한다.
  - 백엔드는 AI 서버에 Job을 맡기고 주기적으로 조회한다(200 완료 / 202 진행 중). 워커가 멈추면 앱에서는 "진행 중"이 계속된다.
- **워커 (재혁, SQS 아래쪽)**: 요청 큐에서 꺼내 **요청에 적힌 대로만 추론**하고, request_id를 담은 결과를 공용 결과 큐로 보낸다.
- 큐: Jeff 요청 큐, LLM 요청 큐(종류별로 분리), 공용 결과 큐 하나.
- 용어: "slm"이 아니라 "llm".

### 1.1 배치와 시연 범위
| 노드 | 위치 | 엔진 |
|---|---|---|
| 재혁 노드 | 재혁 PC (윈도우 + WSL, GPU 1장) | Jeff (+ 개발·시험용 Ollama) |
| 승현 노드 | 승현 쪽 클러스터 (리눅스, GPU) | LLM (vLLM) |
- 시연(2026-12-18)의 핵심 경로는 **초불이 채팅 = LLM 호출 반복**이다. 거래 분류는 규칙으로도 돌아가므로 Jeff는 핵심 경로가 아니다.
- 한 노드에 Jeff와 LLM을 같이 올리는 구성도 지원하지만, 시연 배치는 노드가 나뉜다.

## 2. 모델
- **Jeff**: firelex/jeff (Qwen3.5-0.8B 기반 판단 모델) + LoRA 어댑터. **선택지별 확률**을 돌려준다. 시연까지 현재 어댑터(slm/ask)·문턱 0.2 유지.
- **LLM**: vLLM, Ollama, OpenAI 호환 주소. 생성 결과를 돌려준다.

## 3. 설계 원칙
1. 세션을 관리하지 않는다. 필요한 문맥은 요청 안에 다 있다.
2. Jeff와 LLM을 선택적으로 설치·실행한다. 깔린 것만 불러오고, 그 종류의 큐만 받는다.
3. 윈도우·리눅스 등 다양한 실행 환경을 지원한다.
4. 추론 엔진을 추상화한다. 엔진을 바꿔도 큐 처리 코드는 그대로다.
5. 요청에 포함된 모델과 추론 옵션을 쓴다. 옵션은 거르지 않고 엔진에 넘긴다.
6. 서비스 로직과 독립적으로 추론한다. 결과의 내용은 바꾸지 않고, LLM 결과의 모양만 프로토콜 표준으로 바꾼다 (D55).
7. 노드 단위로 수평 확장한다.
8. 들어오는 포트가 없다. 노드는 꺼내 가기만 하고, 키는 자기 큐 권한만 가진다. (엔진 라이브러리가 프로세스끼리 통신하려고 여는 대기 포트는 루프백에만 묶어서, 바깥에서 들어올 수 없게 한다 — D46)
9. 당겨 가기 기반이다. 처리할 수 있는 만큼만 꺼낸다.
10. 같은 요청이 두 번 처리돼도 안전하다. 결과를 보낸 뒤에만 삭제한다. 기한이 지난 요청도 `EXPIRED_REQUEST`로 답한 뒤 삭제한다. 답할 곳을 믿을 수 없는 메시지(7.6)는 답도 삭제도 하지 않는다 (D54).
11. 기한을 지킨다. 지난 요청은 추론하지 않고, 슬롯 대기·IPC 전송·추론 시간이 모두 한 요청의 기한 안에 든다.
12. 실패도 결과로 돌려준다. 재시도 가능 여부를 붙인다. 워커는 스스로 재시도하지 않는다(엔진이 다시 켜져도 처리 중이던 요청을 다시 보내지 않음).
13. 노드는 자기 능력(가진 모델, 한계)을 밝히고, 못 하는 요청은 분명하게 거절한다.
14. 시작할 때 설치·모델·엔진·큐 권한을 다 점검하고, 엔진이 **준비 완료**를 알리기 전에는 그 엔진의 큐를 받지 않는다.
15. 정상 종료: 받기를 멈추고 → 처리 중인 것만 끝내고 → 못 끝낸 건 지우지 않는다.
16. 모델은 미리 올려 두고 상주시킨다. 요청은 노드가 준비한 모델 중에서 **이름으로 고른다**(원문 25행). 요청 시점에 모델을 새로 올리거나, 요청이 경로·주소를 지정하는 길은 없다.
17. 금융 데이터를 남기지 않는다. 부모·자식 로그, 자식 stderr, SDK 로그 모두 request_id·모델·시간·성공 여부만 남긴다. (예외: request_id 없는 형식 오류에 한해 큐 메시지 ID만 기록 — 7.6)
18. 메시지 형식에 버전을 둔다.

## 4. 폴더 구조

### 4.0 용어 (노드와 추론 추상화)
| 용어 | 뜻 | 위치 |
|---|---|---|
| **노드** | 워커 프로세스 하나 = WorkerNode. Jeff만 / LLM만 / 둘 다(통합) 깔릴 수 있고, 깔린 것에 맞는 요청 큐만 본다. 코드는 같고 설정만 다르다 | `core/runtime/node.py` |
| **백엔드** | 엔진 종류 (jeff.local, llm.vllm, llm.ollama, llm.openai). 종류가 달라도 같은 계약(score / generate)으로 부른다 | `inference/`, 계약은 `contracts/inference.py` |
| **엔진** | 실행 중인 백엔드 인스턴스 = 자식 프로세스와 그 연결 세대 | `host/`, 상태는 `core/models/engine_state.py` |
| **모델** | 요청이 이름으로 부르는 대상. node.yaml에 선언·시작 때 준비, 엔진이 재시작돼도 이름은 유지 | `config/schema.py` → `core/models/registry.py` |
| **노드 능력** | 설정(선언) + 시작 점검 결과 + engine_state로 **계산**한다. 따로 복사해 갱신하지 않는다 | `core/models/capability.py` |

- 노드가 하는 것: 자기 능력을 알고, 맞는 큐만 보고, 받은 요청을 스스로 추론, 결과에 node_id를 붙여 보냄. node_id는 운영 식별용이며 라우팅·중복 제거 키로 쓰지 않는다.
- 노드가 안 하는 것: 세션, 다른 노드에 일 배분, 클러스터 관리, 결과 해석.
- 원격 백엔드(openai 등)는 로컬 GPU로 수용량을 추정하지 않는다. (시작 때 원격 모델 제공 확인은 원문에 없는 기능이라 넣지 않았다. 주소가 틀리면 첫 요청이 BACKEND_UNAVAILABLE로 답한다. 원격 모델을 실제로 쓰게 될 때 다시 판단 — 11/30 부장)

### 4.1 트리
```
AI-Worker/
├── ai_worker/
│   ├── __main__.py                 조립 지점: 설정 읽기 → 구현 생성 → core에 주입 → 실행
│   ├── exceptions.py               파이썬 예외 클래스 (오류 코드와 1:1)
│   ├── schemas/                    주고받는 모양 (외부 의존 없음)
│   │   ├── internal.py             워커 내부 요청·결과
│   │   ├── errors.py               오류 코드 + 재시도 가능 여부
│   │   ├── v1.py                   AI 서버 메시지 형식 ↔ 내부 변환 (MessageCodec 모양을 따름, contracts는 import하지 않음)
│   │   └── jsonsafe.py             믿을 수 없는 JSON 읽기 (숫자·문자열·중첩·중복 키 검사). v1과 LLM 백엔드가 같이 씀
│   ├── contracts/                  약속만 (구현 없음)
│   │   ├── inference.py            JeffEngine.score / LlmEngine.generate
│   │   ├── engine.py               EngineHandle: 시작·준비 대기·호출·중지, 세대 번호, 종료 알림 등록 (자식 프로세스를 다루는 약속)
│   │   ├── transport.py            RequestSource(받기→수신 항목[메시지 ID·수신 핸들·원문], 삭제, 숨김 시간 변경, 되돌리기) / ResultSink(보내기) / MessageCodec(원문→내부 요청 또는 형식 오류[확보한 request_id 포함], 내부 결과→원문)
│   │   └── resources.py            GpuProbe: GPU 여유 메모리 읽기
│   ├── config/
│   │   ├── schema.py               node.yaml 모양·검증 규칙
│   │   └── loader.py               node.yaml·.env 읽기
│   ├── observability/
│   │   └── logs.py                 로그 형식, 허용 필드 외 출력 금지 (부모·자식 공용). 형식 오류 전용 경로만 큐 메시지 ID 허용
│   ├── core/                       워커의 판단 (외부 라이브러리·구현 모듈 import 금지)
│   │   ├── runtime/
│   │   │   ├── node.py             **WorkerNode = 노드 그 자체.** 조립된 부품(bootstrap·lane·lifecycle)을 엮어 켜기·돌리기·끄기를 지휘 (얇게)
│   │   │   ├── bootstrap.py        시작 점검, 엔진 준비 대기
│   │   │   └── lifecycle.py        신호 처리, 정상 종료
│   │   ├── processing/
│   │   │   ├── lane.py             큐 하나의 루프: 슬롯 확보 → 받기 → 해석(codec) → 실행 맡기기 → 결과 직렬화·보내기 → 삭제 → 반납. 수신 직후부터 삭제·되돌리기까지 숨김 연장 작업을 소유
│   │   │   ├── executor.py         요청 하나 실행: 모델 찾기 → engine_state에서 호출 허가 받기 → 엔진 호출 → 결과·오류 변환, 기한 적용
│   │   │   └── scheduler.py        큐·모델별 슬롯 확보·반납, 상한 조정
│   │   └── models/
│   │       ├── registry.py         노드가 가진 모델 목록, 이름 → 엔진 핸들
│   │       ├── capability.py       노드 능력 (가진 모델·한계) 계산
│   │       ├── engine_state.py     엔진 상태의 유일한 소유자: 시작 중·준비·차단·복구 중·중단. 호출 허가와 차단을 한 순서로 판정
│   │       ├── supervisor.py       EngineHandle로 엔진 시작·종료 감지·중지 (스스로 다시 켜지 않음, D50)
│   │       └── gpu.py              GPU 예산 계산·(5단계) OOM 대응 결정
│   ├── host/                       자식 프로세스 다루기 (contracts.engine·resources 구현)
│   │   ├── ipc.py                  메시지 틀, 호출 ID, 연결 세대, 버전 확인
│   │   ├── launcher.py             엔진별 Python으로 자식 실행, EngineHandle 구현. 세대 관리, 자식 종료 시 그 세대의 대기 호출을 한 번만 실패 처리하고 등록된 종료 알림 호출. 리눅스는 자식을 프로세스 그룹으로 띄워 손자까지 끝냄 (D43)
│   │   ├── proxy.py                메인 쪽: JeffEngine/LlmEngine 모양으로 자식에 전달, 대기 호출 관리, 늦은 응답 버림
│   │   ├── child_main.py           자식 입구: 로그 설정 → 어댑터 조립·로드 → 준비 알림 → 요청 처리
│   │   └── gpu_probe.py            GpuProbe 구현 (nvidia-smi 고정 인자·셸 없음, 부모에서 실행)
│   ├── inference/                  엔진 구현 (자식 프로세스 안에서만 import)
│   │   ├── jeff/local.py
│   │   └── llm/
│   │       ├── vllm_backend.py     **본체: 자식 안에서 vLLM으로 직접 추론** (포트 없음, OpenAIServingChat 프로세스 안 호출, 버전 고정 D44, 멈춤 확인 D45, gloo 루프백 D46)
│   │       ├── ollama_backend.py   개발·시험용만 (D41)
│   │       ├── openai_backend.py   워커 밖 원격 모델용 (외부 OpenAI 호환·큰 외부). 본체 아님
│   │       └── http_json.py        두 원격 백엔드 공용 HTTP: 리다이렉트·압축·프록시 거절, 응답 크기 상한, 오류 본문 안 읽음 (D39)
│   ├── inference/echo.py           시험용 엔진 debug.echo: 모델 없이 통로·장애 시험 (설정으로만 동작)
│   └── transport/                  큐 구현 (contracts.transport 구현)
│       ├── sqs_source.py           RequestSource 구현 (boto3): 메시지 ID·핸들·원문 반환, 핸들 하나의 숨김 시간 변경
│       └── sqs_sink.py             ResultSink 구현 (boto3)
├── tests/
│   ├── fakes/                      가짜 transport·가짜 EngineHandle·가짜 GpuProbe
│   ├── architecture/               import 규칙 검사
│   ├── unit/                       core·schemas·host(ipc·proxy)·config (GPU·AWS 없이)
│   └── integration/                실제 자식 프로세스·엔진·로컬 큐 (표시해 두고 선택 실행)
├── scripts/                        엔진별 가상 환경 만들기, 리뷰 묶음 만들기
├── docs/
│   ├── DESIGN.md
│   └── DECISIONS.md
├── examples/send_one.py
├── node.example.yaml
├── .env.example
├── pyproject.toml                  extras, pytest 설정
└── README.md
```

### 4.2 의존 규칙 (자동 검사)
아래 표에 없는 import는 금지. `tests/architecture/`의 ast 테스트로 검사한다.

| 패키지 | import 해도 되는 것 | 금지 |
|---|---|---|
| `schemas`, `exceptions` | 표준 라이브러리 | ai_worker 다른 패키지 전부 |
| `contracts` | schemas, exceptions | 구현 패키지 전부, 외부 라이브러리 |
| `config` | schemas, exceptions, yaml | core, host, inference, transport |
| `observability` | 표준 라이브러리 | ai_worker 다른 패키지 |
| `core` | contracts, schemas, exceptions, config, observability | **host, inference, transport, boto3, torch, 엔진 라이브러리** |
| `host` (child_main 제외) | contracts, schemas, exceptions, observability (GPU는 nvidia-smi 하위 프로세스) | core, inference, transport, boto3 |
| `host.child_main` | 위 + inference | core, transport, boto3 |
| `inference` | contracts, schemas, exceptions, observability, 자기 엔진 라이브러리 | core, host, transport, boto3 |
| `transport` | contracts, schemas, exceptions, observability, boto3 | core, host, inference |
| `__main__` (부모 조립) | contracts, schemas, exceptions, config, observability, core, host(child_main 제외), transport | inference, host.child_main |

- 패키지 `__init__.py`는 아무것도 다시 내보내지 않는다(간접 import로 boto3·torch가 끌려오는 것 방지).
- **조립 지점은 두 곳뿐이다.** 부모 프로세스 조립 = `__main__`, 자식 프로세스 어댑터 조립 = `host/child_main`. 부모 쪽 모듈(`__main__`·core·host의 나머지)이 `host.child_main`이나 `inference`를 import하지 않는지 검사한다.
- **검사 방식:** `tests/architecture/`에서 ast로 import 문을 읽어, 패키지 사이 금지와 패키지별 외부 라이브러리 허용 목록을 함께 검사한다 (별도 도구 없음, D33).
- 순환 금지: 위 표는 한 방향이다 (schemas·exceptions → contracts → config·observability → core / host / inference / transport → __main__).

### 4.3 새로 추가할 때 (어디에 넣나)
| 추가하는 것 | 넣는 곳 | 건드리는 곳 |
|---|---|---|
| 새 LLM 엔진 | `inference/llm/<이름>.py` | `child_main`의 조립 표, pyproject extra |
| 새 메시지 버전 | `schemas/v<n>.py` | `__main__`에서 버전 선택 |
| 새 큐 종류(SQS 외) | `transport/<이름>_source.py`, `_sink.py` | `__main__` 조립 |
| 새 오류 코드 | `schemas/errors.py` + `exceptions.py` | executor의 변환 표 |
| 새 설정 항목 | `config/schema.py` | 쓰는 쪽 |
| 새 엔진 상태 | `core/models/engine_state.py` | scheduler·registry 반응 표 |

### 4.4 계약 (2단계 확정, D36~D38)
코드가 기준이다: `schemas/internal.py`·`errors.py`·`v1.py`, `exceptions.py`, `contracts/*.py`. 요약만 둔다.

| 약속 | 모양 |
|---|---|
| 요청 | `JeffRequest(meta, model, input, choices, instructions?, options)` / `LlmRequest(meta, model, messages, options)` / `SearchRequest(meta, model, action, params)`(D60). `meta = request_id + expires_at(필수)` |
| 결과 | `Success(request_id, node_id, model, output, expires_at?)` / `Failure(request_id, node_id, code, model?, expires_at?)`. Jeff output = 확률만, LLM output = 엔진 응답 그대로, 검색 output = 검색 서버 응답 그대로 |
| 추론 | `async score(model, input, choices, instructions, options, *, budget_s)` / `async generate(model, messages, options, *, budget_s)` / `async search(model, action, params, *, budget_s)` |
| 엔진 핸들 | `async start() → 세대`, `wait_ready / invoke / stop(세대, *, deadline)`, `on_exit(콜백)`. deadline = 부모 단조 시계 |
| 큐 | `async receive / delete / change_visibility / release`, `async send`, codec `decode → 요청 또는 FormatError`, `encode` |
| GPU | `async read() → [GpuMemory(index, total_bytes, free_bytes)]`, 없음 = 빈 목록, 실패 = GpuProbeError |

- v1 와이어 형식(잠정, 승현 전달용)은 `docs/MESSAGE_V1.md`.
- 요청이 고를 수 있는 것은 등록된 모델 이름뿐이다. 옵션은 추론 API 데이터로만 쓰고, 주소·인증·경로·어댑터·호출할 함수는 설정과 요청 타입에서만 정한다.

## 5. 선택적 설치
```toml
sqs    = ["boto3"]
jeff   = ["torch", "transformers"]   # Jeff(git)는 4단계에서 검증한 전체 커밋 해시로 고정해 추가
openai = ["httpx"]   # 원격 모델용 HTTP 클라이언트 (D39)
ollama = ["httpx"]   # 개발·시험용 (D39·D41)
vllm   = ["vllm==0.34.0; sys_platform == 'linux'"]   # 내부 API를 쓰므로 버전 고정 (D44)
llm    = ["ai-worker[openai,ollama]"]
all    = ["ai-worker[sqs,jeff,llm,vllm]"]
```
- **필수 의존성은 최소로 (D33).** 기본은 pyyaml 하나. 새 라이브러리는 꼭 필요할 때만 넣는다. 설정 검증은 dataclasses로 직접, 구조 검사는 ast 테스트로, GPU 읽기는 nvidia-smi(셸 없이 고정 인자)로 한다. 테스트용은 pytest만. 파이썬 3.11.
- 부모 프로세스 환경: `ai-worker[sqs]`. 자식 환경: 자기 엔진 extra만. 부모·자식은 같은 배포 버전을 쓰고, 시작 시 IPC 버전을 확인한다.
- vllm은 자기 torch 버전을 고정하므로 jeff와 다른 가상 환경을 쓴다.
- CUDA용 torch는 README에서 먼저 설치하도록 안내한다.
- **git 의존성은 반드시 전체 커밋 해시로 고정한다** (`jeff @ git+https://github.com/firelex/jeff@<40자 해시>`). 브랜치·태그만 쓰면 같은 워커 커밋도 설치 시점마다 다른 코드를 받는다.
- 설정에 있는데 설치 안 된 엔진은 시작할 때 필요한 extra 이름을 알려 주고 멈춘다.

## 6. 오류 코드
워커 안쪽 이름이다. 큐에 실을 때 `schemas/v1.py`가 AI 서버 프로토콜 이름으로 바꾼다 (D54).

| 코드 | 재시도 가능 | 예 |
|---|---|---|
| BACKEND_UNAVAILABLE | O | 엔진 꺼짐·자식 종료·연결 끊김 |
| TIMEOUT | O | 엔진의 시간 초과 (부모↔자식 사이). 결과로는 EXPIRED_REQUEST |
| MODEL_NOT_SERVED | X | 이 노드에 없는 모델 |
| BAD_REQUEST | X | 형식 오류, 필수 칸 누락 |
| BACKEND_ERROR | X | 엔진이 거절한 옵션 등 그 밖의 오류 |
| EXPIRED_REQUEST | X | 요청 기한이 지남 (추론 전·추론 중 모두) |
| UNSUPPORTED_TASK | X | 이 큐가 받지 않는 작업 |
| UNSUPPORTED_FEATURE | X | 모델이 못 하거나 프로토콜이 막은 기능 |
| PAGE_UNAVAILABLE | O | 검색 서버가 웹페이지 본문을 못 가져옴 (승현 검색 형식, D61) |

GPU 메모리 부족(OOM)은 재시도 가능한 실패로 돌려준다.
선언 안 된 모델은 `MODEL_NOT_SERVED`, 선언된 모델인데 엔진이 죽었으면 `BACKEND_UNAVAILABLE`로 구별한다.

## 7. 동시성·장애 정책

### 7.1 Jeff와 LLM은 서로 독립
- 엔진마다 자식 프로세스를 따로 둔다. 한쪽이 죽어도 다른 쪽은 산다.
- 슬롯은 큐·모델별로만 둔다. 노드 전체가 공유하는 상한은 없다.
- 같은 GPU에서는 메모리는 나눠 막지만 연산 경합은 막을 수 없다.

### 7.2 슬롯은 확보한 뒤 수신
1. 큐 슬롯 N개를 확보한 뒤 최대 N개를 꺼내고, 남은 슬롯은 즉시 반납한다.
2. 메시지를 읽은 뒤 모델 슬롯을 확보한다. 기다리는 시간은 남은 기한 안에서 짧게만.
3. 모델 슬롯을 못 잡으면 숨김 시간을 0으로 바꿔 되돌린다.
4. 자식에 보내기 직전에 engine_state에서 **호출 허가**를 받는다. 확인과 허가는 한 번의 판정이다(확인하고 나서 따로 등록하지 않는다).
   - 허가는 엔진·세대 단위다. 차단은 허가 발급과 같은 순서 안에서 처리된다.
   - 차단 시점에 이미 받은 허가는 끝까지 가되(결과든 실패든), 차단 뒤에는 새 허가를 주지 않는다.
5. 반납은 결과 전송·삭제 후 또는 실패 전송 후, 반드시 finally에서.

### 7.3 책임 분담
| 상황 | supervisor | proxy | executor | lane | engine_state |
|---|---|---|---|---|---|
| 시작 | 자식 실행, 준비 알림 대기 | — | — | 준비 전엔 그 큐 수신 안 함 | 시작 중 → 준비 |
| 자식 종료 | launcher의 종료 알림을 받아 engine_state에 전달 | (launcher가) 그 세대의 대기 호출만 한 번씩 실패로 끝냄 | `BACKEND_UNAVAILABLE` | 결과 전송 후 삭제 | 준비 → 중단 |
| 기한 초과 | — | 기다림 종료, 늦은 응답 버림 | `EXPIRED_REQUEST` | 결과 전송 후 삭제 | 작업 중단 확인 못 하면 → 차단 (반납보다 먼저). 원격 모델은 자식이 답했으면 그대로 준비 (D58) |
| OOM | — | 구분 가능한 오류로 전달 | 재시도 가능 실패 | 결과 전송 후 삭제 | (5단계) 반복 시 → 차단, gpu가 상한 축소 결정 |
| 다시 켜기 | 워커가 스스로 하지 않는다 (D50). 워커 프로세스를 다시 켜는 것은 바깥(사람·운영) | — | — | 중단·차단된 엔진의 큐는 수신 안 함 | 중단·차단 그대로 |

- 엔진이 죽은 순간 처리 중이던 요청은 `BACKEND_UNAVAILABLE`(재시도 가능)로 돌려주고 다시 보내지 않는다 (원칙 12). 재시도는 AI 서버가 정한다.
- engine_state가 바뀌면 scheduler(상한)·registry(노출)·lane(수신)이 그 상태를 읽어서 반응한다. 상태를 바꾸는 곳은 engine_state 하나뿐이다.

### 7.4 단계별 범위 (A안, 2026-11-26 결재)
| 3단계 (최소 host) | 5단계 |
|---|---|
| 엔진별 Python으로 자식 실행, 준비 알림 | GPU 측정·감시, vLLM 비율 계산 |
| 호출·응답 (호출 ID, tool_calls 보존) | OOM 시 상한 축소, 반복 시 차단 |
| 자식 종료 감지 → 그 연결 호출만 실패 | ~~멈춘 엔진 자동 재시작~~ (D50 철회: 워커가 판단할 일 아님) |
| 기한 초과 → TIMEOUT, 늦은 응답 버림 | ~~engine_state의 복구 자동화~~ (D50 철회) |
| 작업 중단 확인 못 하면 엔진 차단, 수동 재시작 후 준비 확인 | |
| 수동 재시작 후 다음 호출 성공까지 시간 측정 | |

### 7.5 숨김 시간 연장
- lane이 메시지를 받은 직후부터 **결과 전송·삭제 또는 되돌리기가 끝날 때까지** 연장 작업을 소유한다(슬롯 대기·추론·결과 전송 대기 모두 포함).
- 모든 종료 경로(성공·실패·예외·정상 종료)에서 연장 작업을 정리한다.
- transport는 핸들 하나의 숨김 시간을 바꾸는 연산만 제공한다.

### 7.6 메시지 해석과 형식 오류
- RequestSource는 수신 항목(메시지 ID·수신 핸들·원문)만 돌려준다. 해석은 lane이 주입받은 codec(schemas/v1)으로 한다. 결과도 같은 codec으로 직렬화한다.
- codec은 두 가지만 돌려준다: **내부 요청**, 또는 **형식 오류**(확보한 request_id가 있으면 담음). 그 밖의 예외는 형식 오류가 아니다.

| 해석 결과 | lane 처리 |
|---|---|
| 형식 오류 + 답해도 됨 (request_id·reply_to 둘 다 맞음) | 오류 결과 발행(`BAD_REQUEST`, 다른 작업이면 `UNSUPPORTED_TASK`) → 발행 성공 후 삭제 |
| 형식 오류 + 답하면 안 됨 (둘 중 하나라도 못 믿음) | 메시지 ID만 기록하고 그대로 둔다. 답·삭제·되돌리기 없음 → 숨김 시간 뒤 다시 보이고, 정리는 요청 큐 redrive 몫 (D54) |
| codec 내부 예외 (형식 오류로 확인 안 됨) | 삭제하지 않고 되돌림. 정상 메시지를 지우지 않기 위함 |

**반복 실패:** 워커는 포기 판단을 하지 않는다(0. 본질). 답을 보낸 메시지만 지우고, 계속 되돌아오는 메시지는 큐의 DLQ가 맡는다(41 노트 A5). DLQ는 운영 전환 때까지 보류 — 그 전에는 로그로 원인을 찾아 고친다.

### 7.7 큐 운영 값 (정해진 것 — 워커가 정하거나 바꾸지 않음)
| 항목 | 값 | 누가 |
|---|---|---|
| 숨김 시간 | 60초 (긴 처리는 7.5대로 연장) | 큐 설정 |
| 롱 폴링 | 20초 | 큐 설정 |
| 메시지 보관 | 1일 — 지나면 SQS가 삭제 | 큐 설정 |
| 요청 기한 | 요청마다 위쪽이 넣음 (기본 10초) | AI 서버 Request Manager |
| 기한 지난 요청 | 추론하지 않고 `EXPIRED_REQUEST`로 답한 뒤 삭제 | 워커 (D54) |
| 대기 목록·주인 없는 결과 정리 | 결과 큐에서 받는 쪽이 처리 | AI 서버 (승현) |
| 반복 실패 메시지 | 보관 1일로 자연 소멸, DLQ는 운영 전환 때 | 큐 설정 |

### 7.8 큐 약속
- 요청 큐마다 **받을 수 있는 모델 목록과 입력 한계**를 정해 두고, 그 목록 중 **하나라도** 준비된 노드는 그 큐를 본다 (D57, 전에는 전부). 처리 속도·동시 처리량은 노드마다 달라도 된다.
- 준비된 모델이 하나도 없으면 그 큐만 꺼내지 않고 쉰다. **엔진이나 큐가 하나도 없어도 노드는 종료 신호까지 켜져 있다** (D57).
- 이 노드에 없는 모델의 요청은 `MODEL_NOT_SERVED`, 있지만 준비가 아닌 모델의 요청은 `BACKEND_UNAVAILABLE`로 답한다.
- 시연 배치(Jeff 큐 = 재혁 노드, LLM 큐 = 승현 노드)는 바로 성립한다. 큐별 모델 목록은 승현과 합의한다.
- 서로 다른 모델 군을 다른 노드 집합에 나눠 줘야 할 때는 모델 군별 큐를 늘린다(운영·AI 서버 결정).

## 8. 미정 사항 (결정하지 말고 선택지만)
- 메시지 형식: 승현이 확정한다. 그 전까지 schemas/v1.py는 잠정안이다.
- 큐별 모델 목록·입력 한계 (7.8, 승현과 합의). 모델 군별 큐를 늘릴 시점.
- 외부 큰 모델(보고서 등)도 워커를 거칠지.
- 모델 이름 목록을 누가 관리할지.
- (보류) 큐 DLQ는 운영 전환 때 (41 노트 A5). 워커에 대체 로직을 두지 않는다.

## 9. 단계와 일정 (WBS)
| 단계 | 내용 | WBS | 기간 |
|---|---|---|---|
| 1 | 구조, pyproject(extras·import 규칙), README, node.example.yaml, docs | 141 | 11/26 |
| 2 | schemas, exceptions, contracts, 가짜 구현·테스트 | 140·141 | 11/26~11/27 |
| 3 | 최소 host + LLM 엔진 (ollama → openai → vllm) | 141 | 11/27~11/30 |
| 4 | Jeff local | 141 | 11/30~12/1 |
| 5 | gpu·OOM (자동 재시작은 D50으로 뺌) | 142 | 11/30~12/4 |
| 6 | transport와 core 연결, 실제 왕복, 옛 sqs_bridge 삭제 | 143 | 12/2~12/5 |

시연 기준 우선순위: 3 → 6 → 4. **첫 목표 = 시연용 LLM 요청 1건 왕복** (엔진 준비 알림 후 수신 → 같은 request_id 결과가 공용 결과 큐에 도착 → 결과 발행 실패 시 원 요청 보존까지 검증). (D32)
