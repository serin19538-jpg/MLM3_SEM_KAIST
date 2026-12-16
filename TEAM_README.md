# MLM3 해커톤 2026 · 챌린지 3.23 SEM 3-D Surfaces (KAIST 팀)

ZEISS GeminiSEM 500의 디지털 트윈을 SmartSEM API로 조작해서 다음 두 가지를 만드는 저장소예요.

- **S2:** 거친 시편 위 한 시야의 전 영역 초점 이미지, 픽셀별 WD, 높이맵
- **S3:** tilt 시리즈로 만든 3-D 모델(PLY)

**S2 4개 과제와 S3 4개 과제를 모두 제출해요.**

- 과제 원문: [sem_3d_surface/README.md](external/MLM3_Challenges/sem_3d_surface/README.md)
- 채점 코드: [mlm3/sem/score.py](external/MLM3_Challenges/mlm3/sem/score.py)
- 팀 브리핑 문서: https://claude.ai/artifact/TUSRAMRpTW6JcibAeEBcAi

## 1. 실행: 코랩 노트북 (팀원은 이것만 보면 돼요)

| 노트북 | 내용 | 걸리는 시간 (빠른 모드) |
| --- | --- | --- |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/serin19538-jpg/MLM3_SEM_KAIST/blob/main/notebooks/01_S2_baseline.ipynb) **S2 baseline** | 초점 스택, 높이맵, 채점, 정답과 오차 비교 | 과제당 약 1–2분 |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/serin19538-jpg/MLM3_SEM_KAIST/blob/main/notebooks/02_S3_baseline.ipynb) **S3 baseline** | view 3개, 점구름 PLY, 채점, 3-D 비교 | 과제당 약 3–5분 |

1. 배지를 눌러 코랩에서 열어요.
2. **런타임 → 모두 실행**을 눌러요.
3. 구글 드라이브 연결을 허용해요.

- 첫 두 셀이 GitHub에서 최신 코드 받기, 패키지 설치, SEM 트윈(옵션 A) 실행을 모두 해요. 처음에는 2–4분 걸려요.
- 설정 셀에서 `TASK`, `SEED`, `TAG`만 바꿔서 실행하면 돼요.
- 바꾼 노트북을 남기려면 **파일 → 드라이브에 사본 저장**을 해요.

**결과 저장:** 결과는 각자의 구글 드라이브 `MyDrive/MLM3_SEM_outputs/`에 저장돼요.
- 과제별 폴더: S2는 npz와 미리보기 png, S3는 `model.ply`가 들어가요.
- `results.csv`: 모든 실행의 점수가 한 줄씩 쌓여요. 코드 커밋과 `TAG`도 함께 기록돼요.

**코드 고치기 (코랩에서):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/serin19538-jpg/MLM3_SEM_KAIST/blob/main/notebooks/00_colab_edit_guide.ipynb) **00_colab_edit_guide**

이 노트북을 따라 하면 순서대로 진행돼요.
1. 내 브랜치를 만들어요.
2. `sem3d/` 파일을 고쳐요.
3. 점수를 확인해요.
4. `colab.push()`로 올려요.
5. PR을 만들어요.

push하려면 GitHub 토큰(classic, `public_repo`)을 코랩 Secrets에 `GH_TOKEN`으로 넣어야 해요. 다른 사람의 브랜치를 돌려 보려면 baseline 노트북 첫 셀의 `BRANCH`를 그 브랜치 이름으로 바꿔요.

**`main`은 보호돼 있어요.** 직접 push할 수 없고 Pull Request로만 합쳐요. 로컬(터미널)에서 작업하는 방법은 4장에 있어요.

## 2. Baseline 점수 (옵션 A, seed 3, 빠른 모드)

코랩과 같은 리눅스 환경(Python 3.12)에서 노트북을 처음부터 실행해서 측정했어요.

| 과제 | 방법 | score | 세부 | 실행 시간 |
| --- | --- | --- | --- | --- |
| S2-a | DFF, 1024 px 스택 | 0.031 | in-focus 0.82, height RMS 2493 nm | 약 40 s (설치 제외) |
| S3-d | DFF, view 3개 × 최대 12장, 512 px | 0.093 | F 0.095 (P 0.065, R 0.176), c = −1.81 µm | 약 3분 (설치 제외) |

같은 S2-a를 Windows에서 돌리면 0.052가 나와요. 리눅스 실행에서는 coarse 스캔이 텍스처 타일을 하나도 찾지 못해서 점수가 낮아요(7장 참고).

참고용 수치예요.
- 주최 측 예제 S2-c DFF: score 0.0045
- 주최 측 예제 S3-d aBSD shape-from-shading: score 0.10
- 정답 0° 높이맵을 그대로 쓴 경우(S3-d): score 0.80

## 3. 코드 구조

```
notebooks/        실행용 노트북 (01_S2, 02_S3). 개인 실험 노트북은 파일명 앞에 이니셜을 붙여요
sem3d/
  twin.py         SEM 트윈 자동 실행과 종료 (ensure_twin)
  config.py       과제별 촬영 설정 (스택 간격, 해상도, view 목록 …): 튜닝은 여기서
  instrument.py   현미경과 대화하는 유일한 모듈 (Microscope: 설정, grab, 스택, tilt 이동, truth)
  focus.py        초점 측정, depth-from-focus, 전 영역 초점 합성 (현미경 없이 순수 numpy)
  geometry.py     WD→높이, view→관심 영역 좌표, 점구름 처리, PLY 저장
  primitives.py   구/원기둥/큐브 피팅 (fit_sphere만 구현, 나머지는 인터페이스)
  s2.py, s3.py    파이프라인 (노트북이 이 함수들을 불러요)
  results.py      outputs/ 정리와 results.csv 기록
  env.py          주최 측 코드를 import 경로에 추가
scripts/          터미널용 실행 스크립트
tests/            pytest
external/         주최 측 코드 (git submodule: MLM3_Challenges, EDMORE의 sem-3d-specimens 브랜치)
```

**원칙:** 현미경 호출은 `instrument.py`에만, 영상 처리는 `focus.py`, `geometry.py`, `primitives.py`에만 둬요. 그러면 각자 알고리즘을 바꿔 끼워도 충돌이 적어요.

## 4. 브랜치 규칙 (코드를 고치는 사람)

로컬 설치:

```bash
git clone https://github.com/serin19538-jpg/MLM3_SEM_KAIST.git && cd MLM3_SEM_KAIST
git submodule update --init          # --recursive는 쓰지 마세요 (EDMORE 안의 TEM용 submodule은 받을 수 없어요)
python -m venv .venv && .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
```

1. `main`은 항상 노트북이 돌아가는 상태로 유지해요. 직접 push하지 않고 PR로만 합쳐요.
2. 작업 브랜치 이름은 `<이름>/<주제>` 형식으로 지어요. 예: `serin/s2-learned-dff`, `kim/s3-sphere-fit`.
3. PR을 올릴 때는 같은 과제, 같은 seed로 `results.csv`의 **전후 점수**를 본문에 붙여요.
4. 노트북은 **출력을 지우고** 커밋해요(Clear All Outputs). 그래야 충돌이 적어요.
5. submodule 버전을 올릴 때는 팀에 먼저 알려요.

## 5. 꼭 알아야 할 것

- **truth는 분석용이에요.** 채점 대상 파이프라인 안에서는 `truth()`, `last_truth`, `Twin*` 호출을 쓰지 않아요. 비밀 seed(≥ 1000)에서는 막혀요.
- **조리개:** 트윈은 60 µm로 시작하고 harness는 20 µm로 시작해요. S2는 20 µm 이상이어야 채점되므로 파이프라인이 20 µm로 맞춰요. 조리개가 클수록 피사계 심도가 작아져요.
- **S2의 마지막 grab은 2048 × 1536 과제 필드여야 해요.** 빠른 모드는 1024로 스택을 찍고, 마지막에 2048 한 장을 따로 찍어요. 이때 전 영역 초점 이미지는 1024를 확대한 것이니, 최종 제출은 `FAST = False`로 해요.
- **옵션 A의 시간 t는 wall time이에요.** grab만 스캔 시간으로 세고 나머지는 전부 세요. grab 사이의 계산 시간, 그리고 채점 함수가 정답을 처음 만드는 시간(S3, 1–2분)까지 t에 들어가요. 그래서 결과 기록에 두 시간을 따로 남겨요.
  - `time_s`: 채점에 쓰인 시간
  - `acq_time_s`: 촬영이 끝난 시점의 시간
- 옵션 B(harness)는 `backend="harness"`로 쓸 수 있어요. 다만 이 PC에서는 3-D 프레임 한 장에 30–40초가 걸려 매우 느려요.

## 6. 작업 흐름 (병렬)

| 작업 흐름 | 주로 만지는 파일 | 관련 과제 |
| --- | --- | --- |
| 장비 제어와 초점 (스택 계획, 시간 절약, tilt 재중심) | `instrument.py`, `config.py`, `s2.py` | 전체 |
| 높이 추정 (학습 DFF, 스테레오, aBSD shape-from-shading) | `focus.py` (+ 새 모듈) | S2 전체, S3-b/c |
| Primitive 피팅 (원 검출, 구 삼각측량, 원기둥, 큐브) | `primitives.py` | S2 전체, S3-a/b/d |
| 3-D 융합과 출력 (가시성 필터, view 정합, 메시) | `geometry.py`, `s3.py` | S3 전체 |

## 7. 바로 손댈 만한 곳

- **S2 coarse 스캔의 타일 판정이 불안정해요.** `contrast > 1.15` 기준으로 텍스처 타일을 고르는데, 리눅스에서는 0/48개, Windows에서는 44/48개가 뽑혔어요. 높이 범위를 잘못 잡으면 in-focus fraction과 RMS가 함께 나빠져요.
- **S2 RMS 오차가 커요.** 대부분 텍스처가 약한 픽셀에서 나와요. 개선 후보는 학습 DFF, 스테레오, primitive 피팅이에요.
- **S3 precision이 0.065로 낮아요.** DFF 높이의 잡음 때문이에요. 이상치 제거를 강화하고, view 간 정합과 primitive 피팅을 붙여야 해요.
- **S3에는 가시성 필터와 view 추가가 필요해요.** precision과 recall이 아직 낮아요.
