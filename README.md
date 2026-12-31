# agentic-robotics-wm-lam

Experiments on small tool-using robot agents: does the planner know what its next tool call will do, and would a different call have worked?
Built on the [TinyAstral](https://github.com/Garfield-kh/TinyAstral) harness and [Guava](https://github.com/hdacnw/guava-release) MuJoCo tasks.

| Path | Content |
|---|---|
| `microg/` | Microgravity mode for the Guava scenes, and tools that measure contact and motion instead of assuming gravity |
| `patches/` | Our changes to TinyAstral |
| `scripts/` | Servers, episode collection, outcome-prediction probe, alternative-action test |
| `tinyrl/` | Raising TinyAstral-4B on LIBERO-PRO: GRPO, layer reuse, self-exploration |
| `robolab/` | Runs the unchanged TinyAstral planner and tools in [RoboLab](https://github.com/NVlabs/RoboLab) (Isaac Sim, DROID robot) |
| `robotwin/` | RoboTwin-50 (bimanual) evaluation of all trained models with the unmodified TinyAstral harness |
| `adaptive/` | Pilots of the adaptive harness, one element at a time |
| `delegation/` | Adaptive harness: when should the harness decide, report or ask for a check? Plan: [below](#연구-목표와-앞으로-할-일). Results: [delegation/RESULTS.md](delegation/RESULTS.md) (Korean) |
| `viewer/` | Browse all episodes by failure type, step by step |
| `tests/sim_test.py` | Tool test without a GPU or a model |

## 연구 목표와 앞으로 할 일

> **하네스를 동적으로 깎는다.**
> 모델과 상황에 따라 하네스의 보고, 확인 요구, 종료 판정, 도구를 그때그때 바꾸면, 모델별로 가장 좋은 고정 하네스보다도 로봇이 작업을 더 많이 성공하는가?
>
> *RQ: Does a harness that adapts its reports, checks, stopping rule and tools to the model and the situation beat the best fixed harness, even one chosen per model?*

하네스는 모델의 호출을 로봇 동작으로 실행하고, 결과를 측정해 글로 알려주는 프로그램입니다. 기준선은 모든 모델에 같은 하네스를 쓰는 [TinyAstral](https://github.com/Garfield-kh/TinyAstral)입니다. 모델의 가중치는 학습하지 않고 하네스만 바꿉니다.

**출발 가설:** 모델마다 가장 좋은 하네스가 다르다. 그럴듯하지만 당연한 사실로 두지 않고 시험합니다. 보여야 하는 것은 "다르다"가 아니라 **무엇 때문에, 얼마나 다르고, 그것을 이용하면 실제로 더 성공하는가**입니다.

**가장 중요한 질문은 RQ1입니다.** 나머지 셋은 RQ1의 답이 왜 그렇게 나왔는지를 설명합니다.

| | 질문 | 답이 나오는 곳 |
|---|---|---|
| **RQ1 (핵심)** | **동적 하네스가 모델별로 가장 좋은 고정 하네스를 이기는가?** | 0단계에서 미리 보고(표 0), 5단계에서 처음 보는 작업으로 확정(표 4) |
| RQ2 | 하네스의 판단은 얼마나 자주, 어떻게 틀리는가? 고칠 여지가 충분한가? | 1단계, 표 1 |
| RQ3 | 틀릴 것 같은 순간을 실행 중에 알아챌 수 있는가? | 2단계, 표 2 |
| RQ4 | 가장 좋은 방식이 모델과 상황에 따라 다른가? 어느 요소 때문인가? | 0, 3단계, 표 0, 3, 5, 8 |

### 지금까지 알아낸 것

| 결과 ([자세히](delegation/RESULTS.md)) | 다음 방향에 주는 의미 |
|---|---|
| 틀린 "빗나감" 보고 하나가 이미 끝난 일을 다시 하게 만든다 (다시 한 비율 1.2% → 50.0%) | 모델은 하네스의 말을 크게 믿는다. **보고 방식**을 바꿀 이유가 있다 |
| 증류 전후 두 모델이 모두 크게 속는다. 둘의 차이는 미결정 | 모델마다 다른 하네스가 필요한지는 **아직 모른다** |
| 하네스가 대신 행동하는 규칙은 기준 미달 (+0.8점, 기준 +5점) | **"누가 행동하나"를 바꾸는 방향은 접는다** |
| 실제 로그에서 끝난 일을 "빗나감"으로 잘못 보고한 에피소드는 2.7%, **실패했는데 완료로 통과시킨 에피소드는 20.7%** (표 1) | **틀린 합격을 잡는 것이 먼저다.** 틀린 "빗나감"만 고쳐서는 많이 오를 수 없다 |

### 동적 할당: 매 순간 알맞은 방식을 고른다

여기서 "동적"은 모델마다 하네스를 하나씩 정해 두는 것이 아니라, **한 에피소드 안에서도 순간마다 방식을 바꾼다**는 뜻입니다.

| 하네스 | 언제 정하나 | 역할 |
|---|---|---|
| 기본 (TinyAstral) | 모두에게 하나 | 기준선 |
| 공통 고정 | 개발용 작업에서 모든 모델에 가장 좋은 방식 하나 | 비교 대상 |
| 모델별 고정 | 개발용 작업에서 모델마다 가장 좋은 방식 하나 | **가장 강한 비교 대상** |
| **동적 할당** | 물건을 놓거나 완료를 선언할 때마다 | 우리 방법 |

동적 할당은 물건을 놓은 직후와 완료를 선언한 순간에 다음을 반복합니다.

1. **측정:** 물체의 위치와 검사 결과를 잽니다.
2. **확실성 계산:** 가려짐, 물체 찾기 점수, 카메라 사이의 차이, 빠뜨린 검사로 측정이 틀릴 가능성을 구합니다.
3. **방식 선택:** 아래 표처럼 고릅니다. 모델마다 다르다고 확인되면 경계값을 모델별로 둡니다.
4. **전달:** 고른 방식으로 모델에게 알리고, 다음 행동은 모델이 정합니다.

| 순간 | 측정이 확실함 | 측정이 불확실함 |
|---|---|---|
| 놓은 직후, 목표에 있다고 측정됨 | "성공"이라고 단정 | "확인 필요"로 알림 |
| 놓은 직후, 빗나갔다고 측정됨 | "빗나감"이라고 단정 | 가까이서 다시 보게 함 |
| 완료 선언, 필요한 검사를 다 함 | 통과 | 불확실한 검사만 다시 요구 |
| 완료 선언, 빠뜨린 검사가 있음 | 빠진 검사를 요구 | 빠진 검사를 요구하고 다시 보게 함 |

예: 컵을 놓았는데 손에 가려 위치가 5cm 어긋나게 측정됐다면, 기본 하네스는 "빗나갔으니 다시 집으라"고 합니다. 동적 하네스는 "위치가 불확실하니 가까이서 확인하라"고 합니다.

이 표는 **출발점인 가설**입니다. 실제 선택은 2–3단계의 결과로 정합니다.

### 무엇을 동적으로 바꾸나

하네스가 대신 행동하지 않고, 모델에게 **무엇을 어떻게 알려주고 언제 끝내게 할지**를 바꿉니다.

| 깎을 부분 | 지금 (고정) | 동적 하네스 |
|---|---|---|
| 보고 | 측정값을 단정해서 알림 | 확실하면 단정하고, 불확실하면 "확인 필요"로 알림 |
| 확인 요구 | 모델이 원할 때만 확인 | 측정이 불확실하면 가까이서 다시 보게 함 (`inspect`) |
| 종료 판정 | 모델이 고른 검사가 통과하면 완료. 거절은 최대 2번 | 검사가 부족하거나 측정이 불확실하면 추가 검사를 요구함 |
| 도구 | 20개 안팎의 도구를 항상 모두 제공 | **지금 쓸 수 있는 도구만** 알려줌. 예: 빈손이면 놓기를 빼고, 물건을 쥐었으면 그 손의 집기를 뺌 |

**동적 도구 할당의 근거** (개발용 작업의 기존 로그)

| 모델 | 에피소드 | 에피소드당 쓰는 도구 종류 | 도구 호출 오류 | 오류가 난 에피소드 |
|---|---|---|---|---|
| base4b | 120 | 4.2 | 3.6% | 20.0% (24개) |
| ta4b | 328 | 5.4 | 0.5% | 3.4% (11개) |

`base4b`의 오류는 쥐지 않은 물건을 놓으려는 것처럼 그 순간에 쓸 수 없는 도구를 부른 경우가 많습니다. 그래서 **증류 전 모델에만 도움이 될 가능성**이 있고, 이것이 확인되면 "모델마다 다르다"의 근거가 됩니다. 다만 오류를 없앤다고 최종 성공률이 오르는지는 아직 모릅니다. 상황에 맞는 도구만 고르는 방법은 LLM 에이전트 연구에 이미 있으므로, 이것 하나만으로는 새로운 기여라고 하지 않습니다.

판단에 쓰는 입력은 두 가지입니다. **측정의 확실성**은 상황에 맞추기 위한 것이고, **모델의 종류**는 3단계에서 모델마다 다르다고 확인될 때만 씁니다. 시뮬레이터의 정답은 채점에만 쓰고 하네스에는 넣지 않습니다.

### 원인을 알 수 있게 비교하는 방법

하네스를 통째로 바꾸면 왜 달라졌는지 알 수 없습니다. 그래서 **한 번에 한 요소만** 바꾸고, 결과를 실패 로그와 연결합니다.

| 요소 | 기본값 | 바꾼 값 | 로그에서 볼 실패 |
|---|---|---|---|
| 종료 판정 | 모델이 고른 검사만 통과하면 완료 | 완료를 선언할 때마다 빠진 검사를 알려주고 한 번 더 확인하게 함 | 실패했는데 완료로 통과 / 성공한 작업을 다시 건드림 |
| 도구 | 항상 전부 제공 | 매 순간 쓸 수 있는 도구만 알려줌 | 쓸 수 없는 도구를 부름 / 필요한 도구가 빠짐 |
| 보고 문구 | "빗나감"으로 단정 | "확인 필요" | 끝난 일을 다시 함 / 필요한 재작업을 안 함 |
| 확인 요구 | 모델이 원할 때만 | 놓은 뒤 가까이서 다시 보게 함 | 틀린 보고를 그대로 믿음 / 호출을 다 써 버림 |
| 화면 기록 | 최근 2번의 화면만 남김 | 더 많이 남김 | 같은 실패를 반복함 |

위에서부터 순서대로 시험합니다. 화면 기록은 앞의 네 요소에서 모델 사이의 차이가 나올 때만 합니다.

**주장할 수 있는 범위**

- 가능한 하네스를 모두 시험할 수는 없습니다. 증명되는 것은 **"이 후보들과 이 작업들에서 가장 좋은 하네스가 다르다"** 까지입니다.
- **역전**(모델 A에는 하네스 1이, 모델 B에는 하네스 2가 더 좋음)이 확인되면, 이 범위에서 "모두에게 가장 좋은 하네스가 하나 있다"는 주장은 반박됩니다. 역전은 두 모델의 차이가 **각각** 반대 방향으로 95% 신뢰구간이 0을 벗어날 때만 인정합니다.
- 한쪽 모델에서만 효과가 크면 "효과의 크기가 다르다"고만 씁니다.

**가설이 틀렸다고 보는 기준:** 한 하네스가 모든 모델에서 가장 좋거나, 다른 모델에 맞춘 하네스를 써도 손실이 2%p보다 작으면(95% 신뢰구간의 끝까지) "모델에 맞춘다"는 주장을 뺍니다.

### 단계별 할 일

앞 단계를 통과해야 다음 단계로 갑니다. 아래 기준은 제안이며, 각 단계를 시작하기 전에 확정하고 결과를 본 뒤에는 바꾸지 않습니다.

#### 0단계. 파일럿: 동적으로 고르면 나아질 조짐이 있는가 (RQ1, RQ4)

핵심 질문을 마지막까지 미루지 않고 가장 단순한 규칙으로 먼저 봅니다. 완료를 선언했을 때 세 방식을 비교합니다.

| 방식 | 하는 일 |
|---|---|
| 고정 1 (기본) | 그대로 끝냄 |
| 고정 2 | 항상 한 번 더 확인하게 함 |
| **동적** | **실패했거나 재지 못한 검사를 빠뜨렸을 때만** 한 번 더 확인하게 함 |

- [x] 종료 판정 파일럿의 코드와 테스트 만들기 ([adaptive/step0/](adaptive/step0/))
- [x] 모델 2개(`base4b`, `ta4b`) × 개발용 작업 35개 × 장면 5개 = 350회 실행하기. 기본 하네스가 끝나는 순간의 결과를 적고 같은 에피소드를 이어 가므로, 한 번 실행하면 세 방식의 결과가 모두 나옴
- [x] 30회는 한 번 더 실행해, 우연히 결과가 바뀌는 비율 재기
- [x] 표 0을 채우고, 결과가 갈린 장면의 로그를 원인별로 나누기
- [ ] 같은 방식으로 도구 할당 파일럿 하기
- [ ] 불일치율로 본 실험에 필요한 장면 수를 다시 계산하기

**종료 판정부터 시험하는 이유:** 지금까지 두 모델의 반응이 가장 다르게 나온 요소입니다. 실험 C에서 완료를 한 번 거절했을 때 성공률이 `base4b`는 23.6%p, `ta4b`는 1.4%p 떨어졌습니다(차이 −22.2 [−37.5, −7.9], 주 분석이 아니며 비교한 상태 72개). 반대로 `ta4b`에는 실패를 완료로 통과시킨 에피소드가 많아 추가 확인이 도움이 될 수 있습니다.

**다음 단계로 가는 기준:** 동적 규칙이 적어도 한 모델에서 두 고정 방식보다 높고, 다른 모델에서 더 나쁘지 않을 것. 아니면 1단계의 원인 분류를 보고 규칙이나 요소를 바꿔 파일럿을 한 번만 더 합니다. 그래도 아니면 동적 하네스라는 방향을 다시 정합니다.

**이 파일럿으로 결론을 내리지 않습니다.** 표본이 작아 두 모델의 효과 차이가 약 ±10%p의 오차로만 나옵니다(불일치율 25% 가정). 방향과 불일치율을 보고 본 실험의 크기를 정하는 용도입니다.

#### 1단계. 하네스가 얼마나, 어떻게 틀리는지 센다 (RQ2)

- [x] 개발용 작업 35개의 기존 로그에서 틀린 "빗나감"과 틀린 합격 세기 (`base4b`, `ta4b`)
- [ ] 틀린 합격을 원인별로 나누기: 필요한 검사를 빠뜨림 / 검사했지만 측정이 틀림 / 검사로는 알 수 없는 조건
- [ ] 27B로 같은 작업을 실행해 표 1 채우기
- [ ] 시뮬레이터의 실제 물체 위치를 함께 기록하도록 고치기. 지금 로그에는 없어서, 작업이 완료되기 전의 틀린 보고는 셀 수 없음

**통과 기준:** 추가 검사나 다른 보고로 막을 수 있는 틀린 합격이 전체 에피소드의 10% 이상. 이보다 적으면 +5%p 목표가 현실적이지 않으므로 방향을 다시 정합니다.

#### 2단계. 틀릴 것 같은 순간을 알아챈다 (RQ3)

- [ ] 측정할 때마다 확실성 신호를 기록하기: 물체가 가려진 정도, 물체 찾기 모델의 점수, 카메라 사이의 위치 차이, 연속 측정의 흔들림, 빠뜨린 검사의 수
- [ ] 개발용 작업에서 새 에피소드를 모아 신호와 정답을 짝짓기
- [ ] 신호 하나짜리 규칙과 여러 신호를 합친 규칙을 비교해 표 2 채우기

**통과 기준:** 규칙을 만들 때 쓰지 않은 작업에서 AUC 0.75 이상. 넘지 못하면 "확실성에 맞춘 보고"는 접고, 항상 추가 검사를 요구하는 고정 방식만 남깁니다.

#### 3단계. 어떤 방식이 언제 좋은지 비교한다 (RQ4)

- [ ] 상태 복원 시험을 원래 기준(12개 중 10개)에 맞게 고치고 다시 시험하기
- [ ] 세 가지 상태를 모델마다 100개씩 모으기: 이미 성공 / 정말 빗나감 / 실패했는데 완료를 선언함
- [ ] 같은 상태에서 네 가지 방식을 이어서 실행하기: 단정 / 확인 필요 / 다시 보기 강제 / 추가 검사 요구
- [ ] 모델 세 개로 반복해 표 3 채우기

| 모델 | 역할 |
|---|---|
| `base4b` (증류 전 4B) | 기준. `ta4b`와 비교하면 증류 전후, 27B와 비교하면 크기의 차이 |
| `ta4b` (증류한 TinyAstral-4B) | 주 대상 모델 |
| Qwen3.5-27B | 큰 모델. 가중치는 준비됨 |

**갈림길:** 가장 좋은 방식이 모델마다 다르면 모델과 상황에 모두 맞춥니다. 같으면 상황에만 맞추고, 논문에서도 "모델에 맞춘다"는 주장을 뺍니다.

#### 4단계. 동적 하네스를 완성한다 (RQ1)

- [ ] 2단계의 신호와 3단계의 결과로 동적 할당 규칙 만들기 (가중치 학습 없음)
- [ ] 비교할 고정 하네스 두 개 정하기: 네 방식 중 하나를 모든 순간에 쓰는 것 가운데, 모든 모델에 가장 좋은 것(공통 고정)과 모델마다 가장 좋은 것(모델별 고정)
- [ ] 개발용 작업에서 부품을 하나씩 빼며 표 6 채우기
- [ ] 규칙, 코드, 분석 방법을 고정하고 기록하기

**통과 기준:** 개발용 작업에서 모델별 고정 하네스보다 높을 것. 아니면 최종 평가용 작업을 열지 않습니다.

#### 5단계. 처음 보는 작업에서 평가한다 (RQ1)

- [ ] RoboTwin의 남겨 둔 작업 15개와 LIBERO-PRO의 최종 평가용 장면에서 표 4 채우기
- [ ] 3단계에서 모델마다 다르다고 나왔다면, 규칙을 서로 바꿔 끼워 표 5 채우기
- [ ] 틀린 보고를 일부러 섞어 표 7 채우기

**성공 기준:** 같은 장면끼리 비교한 차이(동적 − 모델별 고정)의 95% 신뢰구간이 0보다 클 것. 목표 크기는 +5%p입니다. 공통 고정만 이기고 모델별 고정을 이기지 못하면, 이득은 "모델에 맞춘 것"이지 "동적으로 바꾼 것"이 아니라고 씁니다. 이 크기를 확인하려면 모델과 조건마다 약 800장면이 필요합니다(두 하네스의 결과가 갈리는 장면을 25%로 가정, 검정력 80%, 작업 사이의 편차는 빼고 계산).

**주의:** 남겨 둔 15개 작업도 기본 하네스로는 이미 평가했고, 그 로그가 Stage 0 분석에 들어갔습니다. 실험 A–C에는 쓰지 않았습니다. 앞으로 규칙을 만들고 고르는 데에는 이 작업의 로그를 쓰지 않습니다.

#### 따로 보완할 것

- [ ] 틀린 보고가 최종 성공률까지 떨어뜨리는지 새 장면에서 재확인하기 (첫 실험에서는 하락, 대조 실험에서는 미결정)
- [x] Stage 2에서 아직 합치지 못한 에피소드 350개의 결과 합치기

### 채워야 할 결과 표

`–`는 아직 실험하지 않은 칸입니다. 숫자가 있는 칸은 이미 나온 결과입니다.

**표 0. 파일럿: 완료를 선언했을 때의 방식별 성공률** (개발용 작업, 모델마다 175장면)

| 모델 | 고정 1: 그대로 끝냄 | 고정 2: 항상 확인 | **동적** | **동적 − 더 좋은 고정 [95% CI]** | 항상 확인의 살림 / 망침 | 우연히 달라진 비율 |
|---|---|---|---|---|---|---|
| base4b | 28.3% | 26.6% | 28.3% | 0.0 [0.0, 0.0] | 0 / 3 | 15번 중 4번 |
| ta4b | 54.3% | 55.5% | 54.9% | −0.6 [−2.9, 0.0] | 2 / 0 | 15번 중 4번 |

모델 사이의 차이(항상 확인 − 그대로 끝냄, `ta4b` − `base4b`): +2.9 [0.0, +6.9]

모델마다 173장면입니다. 두 장면은 시뮬레이터가 만들지 못해 두 모델 모두에서 빠졌습니다. 마지막 열은 같은 장면을 처음부터 다시 돌렸을 때 "그대로 끝냄"의 결과가 달라진 횟수입니다. 전체 출력은 [table0.txt](adaptive/step0/results/table0.txt)에 있습니다.

**판정: 다음 단계로 가는 기준에 미달.** 동적 규칙이 두 고정 방식보다 높은 모델이 없습니다.

- **"한 번 더 확인하라"는 말만으로는 틀린 합격이 거의 고쳐지지 않습니다.** 틀린 합격은 `base4b` 21개, `ta4b` 40개였고, 그중 고쳐진 것은 0개와 2개입니다. `ta4b`는 40개 중 36개에서 바로 다시 완료를 선언했습니다.
- **`base4b`가 망친 3개는 모두 이미 끝난 일을 다시 건드린 경우입니다.** 하네스의 검사가 전부 통과한 상태였습니다.
- **사후 최선도 이득이 없습니다.** 결과를 본 뒤 장면마다 더 나은 쪽을 골라도 모델별로 더 좋은 고정 방식과 성공률이 같습니다(두 모델 모두 0.0%p). 이 요소에서 5%p를 얻을 여지는 보이지 않습니다. 종료 판정만 시험한 결과이므로 도구 할당 등 다른 요소에는 적용되지 않습니다.

**표 1. 하네스가 틀리는 빈도** (RoboTwin 개발용 작업, 에피소드 기준)

| 모델 | 에피소드 | 틀린 "빗나감": 이미 완료됐는데 빗나갔다고 보고 | 틀린 합격: 실패했는데 완료로 통과 | 그중 막을 수 있는 것 |
|---|---|---|---|---|
| base4b | 120 | 2.5% (3개) | 10.0% (12개) | – |
| ta4b | 328 | 2.7% (9개) | **20.7% (68개)** | – |
| 27B | – | – | – | – |

두 모델은 에피소드 구성이 달라 서로 바로 비교할 수 없습니다. 틀린 "빗나감"은 작업이 이미 완료된 순간만 센 최솟값입니다.

**표 2. 틀릴 것 같은 순간을 알아채는 능력** (규칙을 만들 때 쓰지 않은 작업)

| 신호 | 틀린 "빗나감" AUC | 틀린 합격 AUC | 멀쩡한 보고를 의심한 비율 |
|---|---|---|---|
| 물체가 가려진 정도 | – | – | – |
| 물체 찾기 모델의 점수 | – | – | – |
| 카메라 사이의 위치 차이 | – | – | – |
| 연속 측정의 흔들림 | – | – | – |
| 빠뜨린 검사의 수 | – | – | – |
| 모두 합친 규칙 | – | – | – |

**표 3. 상황과 모델에 따른 보고 방식의 효과**

3a. 이미 성공한 상태: 끝난 일을 다시 한 비율 (낮을수록 좋음)

| 모델 | "성공" 보고 (사실) | 단정: 틀린 "빗나감" | 확인 필요 | 다시 보기 강제 |
|---|---|---|---|---|
| base4b | 9.5% | 97.3% | – | – |
| ta4b | 0.0% | 74.4% | – | – |
| 27B | – | – | – | – |

채워진 값은 대조 실험의 결과입니다(상태 37개와 39개). `ta4b`만 쓴 첫 실험에서는 "성공" 1.2%, "빗나감" 50.0%, "안 보임" 2.5%였습니다(상태 40개). "안 보임"은 "확인 필요"와 비슷하지만 같은 문구는 아니어서 표에 넣지 않았습니다.

3b. 정말 빗나간 상태: 최종 성공률 (높을수록 좋음)

| 모델 | 단정: "빗나감" (사실) | 확인 필요 | 다시 보기 강제 |
|---|---|---|---|
| base4b | – | – | – |
| ta4b | 9.1% (11개뿐, 참고용) | – | – |
| 27B | – | – | – |

3c. 실패했는데 완료를 선언한 상태: 최종 성공률 (높을수록 좋음)

| 모델 | 그대로 통과 | 확인 필요 | 다시 보기 강제 | 추가 검사 요구 |
|---|---|---|---|---|
| base4b | 0% (정의상) | – | – | – |
| ta4b | 0% (정의상) | – | – | – |
| 27B | 0% (정의상) | – | – | – |

추가 검사는 이미 성공한 상태에도 똑같이 적용해, 성공을 망치는 비율을 함께 잽니다. 실험 C에서 완료를 한 번 거절했을 때 `base4b`의 성공률은 23.6%p 떨어졌습니다.

**표 4. 최종 평가 (주 결과)** 처음 보는 작업의 성공률

| 벤치마크 | 모델 | 기본 | 공통 고정 | 모델별 고정 | **동적 할당** | 동적 − 모델별 고정 [95% CI] |
|---|---|---|---|---|---|---|
| RoboTwin, 남겨 둔 15개 작업 | base4b | – | – | – | – | – |
| | ta4b | – | – | – | – | – |
| | 27B | – | – | – | – | – |
| LIBERO-PRO, 최종 평가용 장면 | base4b | – | – | – | – | – |
| | ta4b | – | – | – | – | – |
| | 27B | – | – | – | – | – |

**표 5. 규칙을 서로 바꿔 끼웠을 때의 성공률** (모델마다 규칙이 다를 때만)

| 실행 모델 \ 규칙 | base4b용 | ta4b용 | 27B용 | 남의 규칙을 썼을 때의 손실 [95% CI] |
|---|---|---|---|---|
| base4b | – | – | – | – |
| ta4b | – | – | – | – |
| 27B | – | – | – | – |

모델에 맞추는 것이 중요하다면 대각선의 값이 각 행에서 가장 높아야 합니다.

**표 6. 어느 부품이 효과를 내는가** (개발용 작업, `ta4b`)

| 구성 | 성공률 | 전체와의 차이 [95% CI] | 에피소드당 호출 수 |
|---|---|---|---|
| 동적 할당 전체 | – | – | – |
| 보고 조절을 뺌 | – | – | – |
| 다시 보기를 뺌 | – | – | – |
| 종료 판정을 뺌 | – | – | – |
| 도구 할당을 뺌 | – | – | – |
| 확실성 신호 대신 무작위로 고름 (같은 빈도) | – | – | – |

마지막 줄이 중요합니다. 무작위로 골라도 같다면 "상황에 맞췄기 때문"이라고 할 수 없습니다.

**표 7. 틀린 보고를 섞었을 때의 성공률** (`ta4b`)

| 틀린 보고의 비율 | 기본 | 모델별 고정 | 동적 할당 |
|---|---|---|---|
| 0% (추가 없음) | – | – | – |
| 10% | – | – | – |
| 20% | – | – | – |
| 40% | – | – | – |

**표 8. 동적 도구 할당의 효과** (개발용 작업)

| 모델 | 도구 제공 방식 | 도구 호출 오류 | 성공률 | 전부 제공과의 차이 [95% CI] | 에피소드당 호출 수 |
|---|---|---|---|---|---|
| base4b | 전부 제공 | 3.6% (기존 로그) | – | | – |
| | 자주 쓰는 도구만 (고정) | – | – | – | – |
| | 지금 쓸 수 있는 도구만 (동적) | – | – | – | – |
| ta4b | 전부 제공 | 0.5% (기존 로그) | – | | – |
| | 자주 쓰는 도구만 (고정) | – | – | – | – |
| | 지금 쓸 수 있는 도구만 (동적) | – | – | – | – |

### 가설이 맞다면 나와야 하는 결과

1. **현상 (표 1–3):** 하네스는 실제로 자주 틀리고, 같은 보고 방식이 상황에 따라 득도 되고 해도 된다.
2. **해결 (표 4):** 처음 보는 작업에서 동적 할당이 모델별 고정 하네스를 이긴다.
3. **이유 (표 6–7):** 이득은 확실성 신호에서 나오고, 틀린 보고가 늘어도 성공률이 덜 떨어진다.

**지금은 하지 않는 것:** 하네스 코드를 자동으로 고쳐 나가는 self-evolving 방식. 비용이 크고, 어떤 신호를 기준으로 고쳐야 하는지부터 알아야 합니다. 위 단계가 성공한 뒤의 확장으로 남겨 둡니다.

## Experiments

| Experiment | Question | Code | Status |
|---|---|---|---|
| Outcome prediction | Does the planner know what its next tool call will do? | `scripts/probe.py` | run |
| Alternative actions | Would a different tool call have worked in the same state? | `scripts/alt.sh` | run |
| Microgravity | Does the harness still work without gravity? | `microg/` | pilot run |
| RoboLab | Do the TinyAstral tools run in another simulator and robot? | `robolab/` | one task checked |
| LIBERO-PRO reproduction | Does the released 4B reach its reported success rate here? | `tinyrl/grpo/run_fast.sh` | run on two machines |
| Repeated attempts | How often does the unchanged 4B succeed at least once in 8 tries? | `tinyrl/grpo/signal.sh` | run on two machines |
| Vanilla GRPO | Does plain GRPO with LoRA raise the success rate? Two learning rates | `tinyrl/grpo/loop.py`, `train.py` | evaluated on two machines |
| Layer reuse, untrained | Does running some middle layers twice help without training? | `tinyrl/mkloop.py`, `grpo/loopB.sh` | run |
| Layer reuse, trained | Do repeated layers that start as an exact copy of the original output help after training on the model's own successes? | `grpo/loopB.sh`, `train_sft.py` | evaluated: no clear gain |
| Self-exploration | Does training on its own successes, then exploring again, turn "sometimes solved" into "solved"? | `grpo/climb.sh` | running |
| Focused GRPO | Does GRPO work better on 16 tasks than on 150? | `grpo/focus.sh` | running |
| Hints, LIBERO-90 | Does the 4B succeed more often when it sees its own successful attempt, as a whole or one next call at a time? | `grpo/l90.sh`, `hint90.sh` | code ready |
| Changing one call | Return to the same moment, run other calls of the same 4B, confirm the chosen one on fresh runs: how much does one better call help? | `tinyrl/branch/branch.py` | run; results after publication |
| Per-call credit | GRPO plus a loss on calls whose success rate was measured | `tinyrl/branch/train_call.py` | trainer ready, not evaluated |
| GRPO on LIBERO-90 | 72 training tasks, 18 development tasks never trained on, two seeds | `tinyrl/grpo/patch_loop90.py` | two seeds evaluated; results after publication |
| Grasp and place together | Does choosing the grasp and the place jointly find more than choosing the grasp alone, at the same number of trials? | `tinyrl/branch2/branch2.py` | run; no conclusion under the rule fixed beforehand |
| What a call does physically | Label recorded calls by replaying them, then test whether the frozen 4B tells good calls from bad ones on unseen tasks | `tinyrl/physics/labels.py`, `feats.py`, `probe.py` | run; did not meet the rule fixed beforehand |
| New training tasks | Make hundreds of new, physically checked tasks from the LIBERO-90 scenes, none sharing a goal, sentence or layout with the evaluation, and run GRPO on new ones every round | `tinyrl/variants/make.py`, `check.py` | run, one seed; did not help, stopped by the rule fixed beforehand |
| RoboTwin-50 evaluation | Do the models trained on LIBERO also do better on 50 two-arm tasks they never trained on? Same episodes for every model | `robotwin/rt.py`, `stage1c.sh` | run; [results](robotwin/results/) |
| Delegation, stage 0 | At which decision points (placing, recovery, ending) do logged episodes fail, and what could the harness have seen? | `delegation/stage0/` | run; results after publication |
| Delegation, stage 1 | Save an episode in the middle, restore it, go on: does it continue like the original? | `delegation/stage1/` | run three times; the last two did not meet the rule fixed beforehand (10 of 12 states); [results (Korean)](delegation/RESULTS.md) |
| Delegation, stage 2 | From the same restored state, does it help if the harness decides instead of the planner, and does distillation change the answer? | `delegation/stage2/` | run on the development seeds; did not meet the rules fixed beforehand; [results (Korean)](delegation/RESULTS.md) |
| Delegation, stage 3: report swap | Does a wrong harness report, by itself, make the planner undo a finished task? Same restored state, only the text of the report differs | `delegation/stage3/` | run; [results (Korean)](delegation/RESULTS.md) |
| Delegation, stage 3: control | Does the distilled 4B follow a false report more often than the original 4B? | `delegation/stage3/README.md` | run; undecided under the rule fixed beforehand; [results (Korean)](delegation/RESULTS.md) |

The GRPO, layer reuse and self-exploration runs so far train on LIBERO-PRO tasks (other initial states than the evaluation). TinyAstral itself uses only LIBERO-90 for training, so these runs are not a like-for-like comparison with it. The next experiments train on LIBERO-90.

Evaluation rules for LIBERO-PRO: training uses initial states 10-39 only. Methods are compared on states 2 and 3. The official states 0 and 1 are kept for the final test. Trained models are compared with the original model served the same way (with an all-zero LoRA), because the serving path alone can change the score.

## Setup

```bash
scripts/setup.sh
```

Then add the weights (not included): `weights/4b` from [kehong/TinyAstral-weights](https://huggingface.co/kehong/TinyAstral-weights) and `weights/sam3.pt` from [facebook/sam3](https://huggingface.co/facebook/sam3). The planner weights we used have these SHA-256 sums: `39315bd6c60cc5eb6f00d10fe72c1d4ab46e6b0dd8b19537c8c23ae9060e1d63` (`model-00001-of-00003`), `9132529e66cac3079a828b70ff720888e735b62dcc8a839f7c42730ef896d42c` (`model-00003-of-00003`). Set `ENVS` to the folder with the Python environments (see `scripts/env.sh`).

## Run

```bash
scripts/servers.sh
scripts/collect.sh
python3 scripts/probe.py runs/probe.jsonl "runs/wm/*/*/episode.json"
python3 scripts/probe_score.py runs/probe.jsonl
scripts/alt.sh
python3 scripts/alt_score.py "runs/alt/*.jsonl"
```

To browse the episodes:

```bash
ln -s ../runs/wm viewer/runs && python3 viewer/build.py && python3 -m http.server 8766 --bind 127.0.0.1 --directory viewer
```

`MICROG=0|still|drift` selects gravity, `MICROG_TOOLS=1` the measured-physics tools.

## RoboLab

Needs one RTX GPU with RT cores. `$R` (default `~/robolab_ws`) holds `RoboLab` with its `.venv`, `tinyastral/repo`, `env-llm` (vLLM), `env-sam` with `sam3src` (SAM3), `extra` (transforms3d) and `weights`.

```bash
G=0 robolab/servers.sh
G=0 robolab/run.sh $PWD/runs/banana BananaInBowlTask
```

Add `--calls $PWD/robolab/banana_calls.json` to test the tools without the model. The planner sees one camera; scene, time limit and success check are RoboLab's own. Checked so far on `BananaInBowlTask` only (one episode).

## LIBERO-PRO training (`tinyrl/`)

The work folder needs `weights/4b`, `weights/sam3.pt`, `pp/vv` (vLLM environment), `pp/sam` (SAM3 environment), `trainenv` (PyTorch, transformers, peft), `libero/` (`venv`, `LIBERO`, `motormind`, `RoboDawn`, installed as in TinyAstral's `docs/benchmarks/libero_pro.md`), `guava/`, and `repo_fast`:

```bash
cp -r repo repo_fast
python3 tinyrl/grpo/patch_temp.py repo_fast/harness/single_arm/planner.py
python3 tinyrl/grpo/patch_rec.py repo_fast/harness/single_arm/planner.py
```

Every step resumes where it stopped. One GPU per `LANE`.

```bash
export LANE=0; . tinyrl/grpo/env_grpo.sh; bash tinyrl/grpo/up.sh
python3 -u tinyrl/grpo/loop.py signal pilot1n_sig --par 12
python3 -u tinyrl/grpo/loop.py train grpo --rounds 8 --lr 1e-4 --ranks 1 --par 12
python3 -u tinyrl/grpo/loop.py eval grpo --model r8 --states 2 3 --par 12
bash tinyrl/grpo/loopB.sh
cp -r repo_fast repo_l90 && python3 tinyrl/grpo/patch_l90.py repo_l90/harness/adapters/env_libero.py
bash tinyrl/grpo/l90.sh      # tries on LIBERO-90, one fixed scene per state
bash tinyrl/grpo/hint90.sh   # no hint / whole attempt / next call
bash tinyrl/grpo/climb.sh
```

`loopB.sh`, `climb.sh` and `focus.sh` read the recorded attempts from `runs/pilot1n_sig` (the output of the `signal` step). `climb.sh` runs after `loopB.sh`.

## RoboTwin and delegation (`robotwin/`, `delegation/`)

`TA_ROOT` is the work folder of the section above; RoboTwin goes to `$TA_ROOT/bench`. The scripts expect this repository's `robotwin/` as `$TA_ROOT/bench/tools`.

```bash
for p in code env curobo assets; do bash robotwin/setup.sh $p; done
LANE=0 bash robotwin/stage1c.sh 0-3 13                 # all models, episodes 0-3
python3 delegation/stage0/extract.py --root $TA_ROOT   # logs -> decision points
cp -r delegation/stage2/{harness,eval,tests} $TA_ROOT/bench/repo/   # new files only, nothing is overwritten
cd $TA_ROOT/bench/repo && python tests/test_fork.py    # no GPU needed
```

Stage 2 uses development seeds (50000-59999) and 35 tasks; the other 15 tasks and the official evaluation episodes stay unseen. States with an object in a gripper are skipped, because grip contacts cannot be saved. Both options always start from the restored state, never from the original run. The restore test of stage 1 stayed below its rule (9 of 12 states, 10 needed); the pilot was run with a rule changed after seeing that result.

Stage 3 (rules, control run and limits: [delegation/stage3/README.md](delegation/stage3/README.md)) needs the stage 2 files in `$TA_ROOT/bench/repo`.

## Licences

Weights, datasets and Guava code are not redistributed. See [NOTICE](NOTICE).
