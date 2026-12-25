# vlm-ambiguity-gate

YOLO가 **애매하게 판단한 박스만** 경량 결정 VLM(OmniJev-0.8B)에 다시 물어 오탐을 걸러내는 이벤트 기반 판정 게이트입니다. 노트북 RTX 3060(6GB)에서 동작합니다.

- **한 줄로:** CCTV 사람 탐지에서 AI가 헷갈려 하는 장면만 골라 작은 AI에게 한 번 더 확인시켜, 잘못 잡은 것을 줄였습니다.
- **결과:** 처음 보는 영상에서 진짜 사람을 5%만 놓치는 조건으로 잘못 잡은 것의 62%를 걸러냈습니다. 같은 조건에서 OpenAI 상용 API는 14.5%였습니다.
- **환경:** 노트북 GPU(6GB) 한 대로 데이터 준비, 미세조정, 평가까지 직접 했습니다.

## 왜 필요한가
MOT17-02에서 YOLO11n(입력 1280)만 썼을 때, 신뢰도 기준을 올리면 오탐은 줄지만 사람도 함께 놓칩니다.

| 신뢰도 기준 | 정밀도 | 재현율 |
|---|---|---|
| ≥ 0.25 | 0.785 | 0.395 |
| ≥ 0.6 | 0.976 | 0.221 |

오탐은 신뢰도 **0.25\~0.6 구간에 몰려 있습니다** (오탐 비율: 02번 24\~54%, 04번 31\~45%, 09번 42\~60%). 이 구간만 VLM에 물으면 낮은 기준의 재현율을 지키면서 정밀도를 올릴 수 있습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/fp_ratio_by_conf_dark.png">
  <img alt="YOLO 신뢰도 구간별 오탐 비율" src="docs/img/fp_ratio_by_conf.png">
</picture>

*신뢰도가 낮을수록 오탐이 많습니다. 회색 칸(0.25\~0.6)에서는 박스 10개 중 2\~9개가 오탐이라, 이 구간만 VLM에게 한 번 더 물어봅니다. 0.6을 넘으면 오탐이 크게 줄어서 그대로 믿습니다. (0.05 간격으로 나눴고, 정답이 애매한 IGN 박스는 뺐습니다)*

## 구조
~~~
프레임 → YOLO11n → 신뢰도 ≥ 0.6       : 유지
                 → 신뢰도 0.25 ~ 0.6  : 크롭 → OmniJev-0.8B "사람인가?" → p_not > 0.937 이면 제거
                 → 신뢰도 < 0.25      : 버림
~~~

```mermaid
flowchart LR
  F["프레임"] --> Y["YOLO11n"]
  Y -->|"conf ≥ 0.6"| K["유지"]
  Y -->|"0.25 ≤ conf < 0.6"| C["크롭<br/>여백 30% · 최소 높이 336px"]
  Y -->|"conf < 0.25"| D["버림"]
  C --> J{"OmniJev-0.8B<br/>사람인가?"}
  J -->|"p_not ≤ 0.937"| K
  J -->|"p_not > 0.937"| R["오탐으로 제거"]
```

- 판정 모델: OmniJev-0.8B (Qwen3.5-0.8B + LoRA + 판정 헤드). 글을 생성하지 않고 선택지별 확률을 forward 1회로 출력하는 Jev 계열 결정 모델
- 질문: "surveillance camera 크롭, 작거나 흐리거나 잘려도 보행자인가" (`scripts/prompts.py`의 P1)
- 입력: 박스 주변 여백 30%, 높이 336px 미만이면 확대

## 데이터 분할 (영상 단위로 완전히 분리)
| 용도 | MOT17 영상 | 크롭 수 |
|---|---|---|
| 학습 | 04, 05, 09, 11, 13 | 2,583 |
| 검증 (시점·문구·기준값 선택) | 10 | 417 |
| 시험 (마지막 1회 채점) | 02 | 400 (사람 200 / 사람 아님 200) |

- 사람 = YOLO 박스가 보행자 정답과 IoU ≥ 0.5
- 사람 아님 = 어떤 정답과도 IoU < 0.1인 배경 오탐 + MOT17 방해물(마네킹 등)·반사 박스
- 박스 어긋남(정답과 IoU 0.1\~0.5)과 멈춘 사람은 정답이 애매해 제외

## 결과 (시험 영상 MOT17-02)
| 단계 | 정확도 | AUROC | 오탐 제거 @사람손실 5% | @10% |
|---|---|---|---|---|
| 제로샷 (초기 문구) | 0.515 | 0.791 | 31.5% | 44.5% |
| + 판정 헤드 미세조정 | 0.745 | 0.828 | 43.0% | 49.5% |
| 제로샷 (개선 문구 + 여백·확대) | 0.695 | 0.802 | 29.5% | 51.5% |
| **+ 판정 헤드 미세조정 (최종)** | **0.760** | **0.870** | **62.0%** | **72.0%** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/tradeoff_test02_dark.png">
  <img alt="MOT17-02 시험 영상: 오탐 제거율 vs 사람 손실" src="docs/img/tradeoff_test02.png">
</picture>

*선이 왼쪽 위에 붙을수록 좋습니다. 진짜 사람은 적게 지우면서 오탐은 많이 걸러낸다는 뜻입니다. 파란 점 2개는 실제로 쓰는 기준값으로, 검증 영상에서 미리 정했습니다. 예를 들어 오른쪽 점은 사람 7.5%를 잃는 대신 오탐 66%를 지웁니다.*

**운영 기준값은 검증 영상(MOT17-10)에서 정하고 시험 영상에 그대로 적용:**
합격선은 검증 영상의 진짜 사람 크롭 p_not의 95% / 90% 분위수(`np.quantile`, 선형 보간)입니다.
보간 때문에 검증 영상의 사람 손실은 5.1% / 10.2%입니다. 근거 로그: `logs/18_operating_point.txt` (로컬 실행 로그, 저장소 미포함)

| 합격선 산출 | 기준 | 검증 사람 손실 | 시험 오탐 제거 | 시험 실제 사람 손실 |
|---|---|---|---|---|
| 검증 사람 p_not 95% 분위수 | p_not > 0.975 | 5.1% | 45.0% | 1.5% |
| 검증 사람 p_not 90% 분위수 | p_not > 0.937 | 10.2% | 66.0% | 7.5% |

지연: 크롭 1장당 약 330ms(질문 2개, 전처리 포함), VRAM 1.88GB. 측정 조건은 [`docs/measure_conditions.md`](docs/measure_conditions.md).

### 상용 API 비교 (OpenAI Decisions API, gpt-6-luna)
같은 크롭(I2)·같은 지표·같은 합격선 규칙으로 검증 영상 417장과 시험 영상 400장을 채점했습니다.
호출 실패 0건, 입력 토큰 기준 비용은 문구 탐색 포함 약 $0.13(최종 비교 두 설정만 약 $0.05)입니다.

| 모델 | 검증 AUROC | 시험 AUROC | 시험 오탐 제거 @사람손실 5% | 시험 정확도 |
|---|---|---|---|---|
| **OmniJev 최종 (헤드 미세조정)** | **0.861** | **0.870** | **62.0%** | **0.760** |
| OpenAI, 문구 P1 | 0.711 | 0.603 | 14.5% | 0.502 |
| OpenAI, 문구 verify2 (검증 1등) | 0.739 | 0.602 | 15.5% | 0.510 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/pnot_hist_test02_dark.png">
  <img alt="시험 영상 p_not 분포: OmniJev vs OpenAI" src="docs/img/pnot_hist_test02.png">
</picture>

*두 모델이 같은 크롭 400장에 매긴 '사람 아님' 점수(p_not)입니다. OmniJev(왼쪽)는 오탐(주황)에 높은 점수를 줘서 점선 하나로 쉽게 가를 수 있습니다. OpenAI(오른쪽)는 사람과 오탐 모두에 거의 0점을 줘서 가를 방법이 없습니다.*

- **문구 탐색**: 문구 6세트·점수법 11가지를 검증 영상에서만 비교하고, 1등(verify2)만 시험 영상에 1회 적용했습니다.
  탐색(`08`)은 이미지 앞에 탐지기 맥락 문장을 붙인 입력이라, 같은 P1 질문이라도 `07`의 입력("Evaluate this image crop.")과 다릅니다.
  탐색 입력 기준 P1의 검증 AUROC는 0.675입니다.
- **관찰**: 시험 400장에서 OpenAI가 '사람 아님'을 고른 크롭은 P1 1장, verify2 4장뿐입니다(모두 실제 오탐).
  P1의 p_not은 0.01 단위로만 나오고 시험 316/400장이 0.00이라, 합격선으로 가를 여지가 거의 없습니다.
- **해석**: 문구 조절로 얻은 이득은 검증 영상(이동 카메라)에서 시험 영상(고정 카메라)으로 옮겨 가지 않았고,
  판정 헤드를 미세조정한 OmniJev의 우위는 그대로 유지됐습니다.
- **재현** (API 키는 `.env`에 두고 커밋하지 않음):
  `python scripts/07_eval_api.py --providers openai`
  `python scripts/08_sweep_api_prompts.py --split val` → `python scripts/08_sweep_api_prompts.py --final`
  근거 로그: `logs/23~27_*.txt` (로컬 실행 로그, 저장소 미포함)

## 미세조정 방법
- 백본(Qwen3.5-0.8B)과 LoRA는 고정하고 **판정 헤드(4.21M 파라미터)만 학습**. OmniJev 저장소에 학습 코드가 없어 직접 작성 (`scripts/04_finetune_head.py`)
- 크롭마다 백본을 한 번 통과시켜 헤드 입력을 저장한 뒤 헤드만 반복 학습. 저장 입력으로 계산한 값이 실제 추론값과 같은지 확인 후 진행
- 손실: 로그 점수(적정 채점 규칙) + 참/거짓 질문 로그 손실 + 확률합 초과 벌점
- AdamW, 학습률 1e-4, 가중치 감쇠 0.01, 배치 32, 최대 15에폭, 시점은 검증 AUROC로 선택

## 배운 점
1. **제로샷 실패의 주원인은 질문 문구였다.** "fully visible real person"이 흐릿하거나 잘린 CCTV 보행자를 밀어내, 진짜 사람의 96%를 사람 아님으로 판정했다. 문구만 바꿔도 (검증 영상 기준) 사람 인식이 0.4% → 71%.
2. **같은 영상 안에서 무작위로 나눈 검증은 과대평가된다.** 검증 0.98 vs 처음 보는 영상 0.73. 이웃 프레임이 거의 같은 장면이기 때문.
3. **처음 보는 장면에서는 검증 손실과 정확도가 반대로 움직일 수 있다.** 손실로 시점을 고르니 1에폭이 선택됐다. 구분 능력(AUROC)으로 고르도록 변경.
4. **문구·입력·기준값은 모두 검증 영상으로만 골랐다.** 시험 영상은 마지막에 한 번만 채점.

## 한계와 다음 단계
- LoRA는 학습하지 않음 (판정 헤드만). 다음 단계: LoRA 학습, 데이터 추가
- 미세조정 후 확률 보정이 나빠짐 (ECE 0.057 → 0.170) → 검증 데이터로 온도 보정 필요
- 크롭 단위 평가. 추적(ByteTrack)으로 같은 사람에게 한 번만 묻는 전체 프레임 파이프라인과 호출 비율 측정은 다음 단계
- 시험 영상 1개, 학습 1회(시드 0)

## 재현
~~~bash
python scripts/01_yolo_baseline.py --seq <MOT17>/train/MOT17-02-FRCNN          # 04,05,09,10,11,13도 동일
python scripts/02_build_crops.py --split test_i2 --seqs MOT17-02-FRCNN --per-class 200 --pad 0.3 --min-h 336
python scripts/02_build_crops.py --split train6_i2 --seqs MOT17-04-FRCNN MOT17-05-FRCNN MOT17-09-FRCNN \
  MOT17-10-FRCNN MOT17-11-FRCNN MOT17-13-FRCNN --per-class 1500 --pad 0.3 --min-h 336
python scripts/06_sweep_prompt_input.py --manifest <crops>/val10.csv                 # 문구·입력 선택 (검증 영상)
python scripts/04_finetune_head.py --train <crops>/train6_i2.csv --val-seq MOT17-10-FRCNN \
  --select auroc --epochs 15 --patience 5 --prompt P1 --out runs/ft/head_i2p1.pt
python scripts/03_eval_omnijev.py --manifest <crops>/test_i2.csv --tag headft_i2p1 --head runs/ft/head_i2p1.pt --prompt P1
~~~
OmniJev 코드(`tinnel123666888/OmniJev`)와 가중치(`tinnel123/OmniJev-0.8B`, `Qwen/Qwen3.5-0.8B`)는 따로 받아야 합니다.

## 라이선스
- 이 저장소의 코드: MIT
- OmniJev-0.8B 어댑터·헤드: **PolyForm Noncommercial 1.0.0** (비상업 연구 목적으로만 사용, 이 저장소에 가중치 미포함)
- Qwen3.5-0.8B: 자체 라이선스
- MOT17: CC BY-NC-SA 3.0, 영상·크롭은 이 저장소에 포함하지 않음
