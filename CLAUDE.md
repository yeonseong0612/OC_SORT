# CLAUDE.md — OC-SORT → YOLOv8-SMOT 트래커 개조

이 문서는 **원본 OC-SORT 코드를 MVA 2025 SMOT4SB 챌린지 우승팀(DL Team)의 YOLOv8-SMOT 트래커로 개조**하기 위한 작업 가이드다. Claude Code는 이 문서를 프로젝트의 단일 진실 원천(source of truth)으로 삼아 작업한다.

---

## 1. 목표

SMOT4SB(UAV에서 촬영한 작은 새 다중객체 추적) 시나리오에 맞게, OC-SORT의 **연관(association) 단계**를 DL Team 방식으로 개조한다. 개조 대상은 **트래커(association)뿐**이며, 검출기(YOLOv8-SOD, SliceTrain)는 이 저장소의 범위가 아니다.

DL Team은 OC-SORT에 아래 3가지를 추가해 공개 테스트셋 기준 **SO-HOTA 44.20 → 55.21** (약 1.25배)로 끌어올렸다.

1. **Motion Direction Maintenance** — 속도 방향을 EMA로 평활화
2. **Bounding Box Expansion** — 박스를 확대한 뒤 IoU 계산
3. **Distance Penalty** — DIoU식 중심거리 페널티를 IoU에 결합
4. (부가) **ByteTrack 통합** 및 매칭 threshold 튜닝

---

## 2. 원본 OC-SORT 코드 구조 (수정 지점)

핵심 파일은 모두 `trackers/ocsort_tracker/` 아래에 있다. (경로가 다르면 `ocsort.py` / `association.py`를 먼저 찾을 것.)

### `association.py` — 유사도 함수와 매칭
- `iou_batch(b1, b2)` : 표준 IoU
- `diou_batch(b1, b2)` : DIoU. `iou - inner_diag/outer_diag` 계산 후 `(diou+1)/2`로 [0,1] 정규화. **개조할 유사도 함수의 뼈대가 되는 참고 구현.**
- `speed_direction_batch(dets, tracks)` : 각 트랙의 이전 관측→각 검출 방향(단위벡터, (dy,dx) 순서)
- `associate(detections, trackers, iou_threshold, velocities, previous_obs, vdc_weight)` :
  - **1차 연관**. 내부에서 `iou_matrix = iou_batch(detections, trackers)`를 **하드코딩**해 쓴다 → 여기를 개조 유사도로 교체해야 한다.
  - OCM(Observation-Centric Momentum) 각도 비용: `velocities`(트랙별 저장 속도)와 `speed_direction_batch` 결과의 코사인으로 `angle_diff_cost`를 만든다. **`velocities`는 각 트랙의 `self.velocity`**이므로, EMA는 `self.velocity` 계산만 바꾸면 이 경로에 자동 반영된다.
  - `ASSO_FUNCS` 딕셔너리(`ocsort.py`에 정의)에는 `iou/giou/ciou/diou/ct_dist`가 등록돼 있다.

### `ocsort.py` — 트래커 본체
- `speed_direction(bbox1, bbox2)` : 두 박스 중심 간 방향 단위벡터 (dy,dx). EMA의 순간속도 계산에 사용.
- `class KalmanBoxTracker` : 트랙 하나의 상태
  - `__init__` : `self.velocity = None`, `self.delta_t = delta_t` 등 초기화. **EMA 계수(`ema_alpha`)를 여기에 추가.**
  - `update(bbox)` : `self.last_observation.sum() >= 0`이면 delta_t 프레임 전 관측을 찾아 `self.velocity = speed_direction(previous_box, bbox)`로 방향을 계산한다. **이 한 줄이 EMA 개조의 핵심 지점.**
- `ASSO_FUNCS = {"iou": iou_batch, ...}` : **여기에 개조 유사도 함수를 등록.**
- `class OCSort`
  - `__init__(det_thresh, max_age=30, min_hits=3, iou_threshold=0.3, delta_t=3, asso_func="iou", inertia=0.2, use_byte=False)` : **하이퍼파라미터/기본값을 SMOT4SB용으로 조정.**
  - `update(output_results, img_info, img_size)` : 프레임별 메인 루프.
    - **1차 연관**: `associate(dets, trks, self.iou_threshold, velocities, k_observations, self.inertia)` 호출.
    - **2차(BYTE) 연관**: `self.use_byte`가 True일 때, 저점수 검출(`dets_second`)과 미매칭 트랙을 `self.asso_func`로 재연관.
    - **3차(OCR) 연관**: 미매칭 검출/트랙을 `last_observation` 기준 `self.asso_func`로 재연관.
    - 2·3차 게이팅 threshold는 현재 `self.iou_threshold`를 그대로 쓰지만(주석에는 -0.1 언급), **DL Team은 `iou_threshold - 0.08`을 쓴다.**

### `kalmanfilter.py`
- 상수속도 칼만필터. **수정 불필요.**

---

## 3. 개조 사양 (DL Team, 논문 검증됨)

> 논문: *YOLOv8-SMOT: An Efficient and Robust Framework for Real-Time Small Object Tracking via Slice-Assisted Training and Adaptive Association* (arXiv:2507.12087).
> 공식 구현: https://github.com/Salvatore-Love/YOLOv8-SMOT — **작업 시작 전 이 저장소를 참고 구현으로 확인해 정확한 로직을 대조할 것.**

### 3.1 Motion Direction Maintenance (EMA)

**동기**: 새는 속도·방향이 불규칙하다. OC-SORT처럼 "k프레임 전 관측"으로 방향을 한 번에 계산하면 급회전에 취약하다. 순간속도를 EMA로 평활화하면 더 안정적인 방향 신호를 얻는다. (학습셋 통계상 76.2%의 새가 인접 프레임 대비 속도 변화 ±20% 이내 → 준등속 가정이 대체로 유효.)

**수식 (논문 Eq. 3.1)**:
```
v_EMA^t = α · v_EMA^{t-1} + (1 - α) · v_ins^{t-1}
```
- `v_ins` = **순간(프레임 간) 속도 방향** = 직전 관측과 현재 관측 중심 사이의 방향
- `α = 0.8` (학습셋 교차검증으로 결정)

**수정 위치**: `ocsort.py`의 `KalmanBoxTracker`
- `__init__`에 `ema_alpha=0.8` 인자/속성 추가
- `update()`의 속도 계산부를 교체:
  - 기존: delta_t 프레임 전 관측(`previous_box`)으로 `self.velocity`를 매번 새로 계산
  - 개조: **직전 관측(`self.last_observation`)** 으로 순간속도 `v_ins`를 구하고, EMA로 누적. 첫 속도는 `v_ins` 그대로. 블렌딩 결과는 **단위벡터로 재정규화**(코사인 비용에 들어가므로).

**참고 구현 스케치**:
```python
# KalmanBoxTracker.__init__  (추가)
self.velocity = None
self.ema_alpha = ema_alpha   # 0.8

# KalmanBoxTracker.update(bbox)  (기존 velocity 계산 블록 교체)
if self.last_observation.sum() >= 0:      # 직전 관측이 있으면
    v_ins = speed_direction(self.last_observation, bbox)   # 순간 방향
    if self.velocity is None:
        self.velocity = v_ins
    else:
        v = self.ema_alpha * self.velocity + (1.0 - self.ema_alpha) * v_ins
        n = np.sqrt((v ** 2).sum()) + 1e-6
        self.velocity = v / n              # 단위벡터로 정규화
```
> 주의: `self.velocity`는 `associate()`의 `velocities`(=inertia)로 전달되므로, 이 변경만으로 OCM 각도 비용에 EMA가 반영된다. `k_observations`/`delta_t` 경로는 그대로 둔다.

### 3.2 Bounding Box Expansion

**동기**: 작은 객체는 프레임 간 박스가 아예 겹치지 않아 IoU=0이 되기 쉽다. 다만 작은 객체는 대변위 확률이 낮으므로, **박스를 확대**하면 "보통 크기 객체 매칭"처럼 IoU가 살아난다. 학습셋 분석상 대다수 타깃의 x·y 프레임 간 변위가 각 박스 폭·높이의 2배를 넘지 않음 → **확대 배율 2**.

**수정 위치**: `association.py`
- 박스를 중심 고정으로 폭·높이 ×`expand_scale` 확대하는 헬퍼 추가
- 확대된 박스로 IoU 계산 → `ExpandedIoU`

### 3.3 Distance Penalty (DIoU식)

**동기**: 객체가 프레임 간 큰 변위를 보이지 않는다는 사전지식을 활용해, 중심거리를 페널티로 추가한다(DIoU와 동형). 확대 IoU만으로는 구분되지 않는 근접 후보들을 중심거리로 변별한다.

**수식 (논문 Eq. 3.2)**:
```
Similarity = (ExpandedIoU - NormalizedDistance + 1) / 2
```
- `NormalizedDistance` = 중심거리² / (두 박스를 감싸는 최소 사각형 대각선)²  ← DIoU 페널티항
- `(x + 1)/2`로 [0,1] 정규화 (기존 `diou_batch`의 `(diou+1)/2`와 동일 컨벤션)

**참고 구현 스케치** (`association.py`에 추가 — 기존 `diou_batch`를 확대 박스 버전으로 변형한 형태):
```python
def expand_bbox(bboxes, scale=2.0):
    """[x1,y1,x2,y2...] 박스를 중심 고정으로 scale배 확대. 추가 열(score 등)은 무시."""
    cx = (bboxes[..., 0] + bboxes[..., 2]) / 2.0
    cy = (bboxes[..., 1] + bboxes[..., 3]) / 2.0
    w  = (bboxes[..., 2] - bboxes[..., 0]) * scale
    h  = (bboxes[..., 3] - bboxes[..., 1]) * scale
    return np.stack([cx - w/2, cy - h/2, cx + w/2, cy + h/2], axis=-1)

def expanded_diou_batch(bboxes1, bboxes2, expand_scale=2.0):
    """ExpandedIoU + DIoU식 거리 페널티. 반환값 [0,1]."""
    b1 = np.expand_dims(expand_bbox(bboxes1[..., :4], expand_scale), 1)
    b2 = np.expand_dims(expand_bbox(bboxes2[..., :4], expand_scale), 0)

    xx1 = np.maximum(b1[..., 0], b2[..., 0]); yy1 = np.maximum(b1[..., 1], b2[..., 1])
    xx2 = np.minimum(b1[..., 2], b2[..., 2]); yy2 = np.minimum(b1[..., 3], b2[..., 3])
    w = np.maximum(0., xx2 - xx1); h = np.maximum(0., yy2 - yy1); inter = w * h
    union = ((b1[..., 2]-b1[..., 0])*(b1[..., 3]-b1[..., 1])
             + (b2[..., 2]-b2[..., 0])*(b2[..., 3]-b2[..., 1]) - inter)
    expanded_iou = inter / union

    cx1 = (b1[..., 0]+b1[..., 2])/2; cy1 = (b1[..., 1]+b1[..., 3])/2
    cx2 = (b2[..., 0]+b2[..., 2])/2; cy2 = (b2[..., 1]+b2[..., 3])/2
    inner = (cx1-cx2)**2 + (cy1-cy2)**2
    xc1 = np.minimum(b1[..., 0], b2[..., 0]); yc1 = np.minimum(b1[..., 1], b2[..., 1])
    xc2 = np.maximum(b1[..., 2], b2[..., 2]); yc2 = np.maximum(b1[..., 3], b2[..., 3])
    outer = (xc2-xc1)**2 + (yc2-yc1)**2 + 1e-9
    normalized_distance = inner / outer

    return (expanded_iou - normalized_distance + 1.0) / 2.0
```
> 중심 기준 확대이므로 중심거리(inner)는 원본/확대가 동일하고, 감싸는 박스(outer)만 확대 반영된다. 세부 선택(감싸는 박스를 원본으로 할지 확대로 할지)은 **공식 repo 구현과 대조해 맞출 것.**

### 3.4 개조 유사도를 매칭에 연결

- `ocsort.py`의 `ASSO_FUNCS`에 등록: `"expanded_diou": expanded_diou_batch`
- `OCSort.__init__`의 기본 `asso_func="expanded_diou"`
- **1차 연관**: `associate()`가 내부에서 `iou_batch`를 하드코딩하므로, `associate()`에 `asso_func` 인자를 추가하고 호출부에서 `self.asso_func`를 넘긴다. (게이팅 `a = (iou_matrix > iou_threshold)`도 같은 행렬을 쓰므로 자동 반영. 개조 유사도가 [0,1]로 정규화돼 threshold 0.25가 그대로 유효.)
- **2·3차 연관**: 이미 `self.asso_func`를 쓰므로 등록만으로 반영. 단, 게이팅 threshold를 `self.iou_threshold - self.thresh_decrement`(=0.25-0.08)로 바꾼다.

### 3.5 ByteTrack 통합 및 threshold

- `use_byte=True`로 2차(저점수) 연관 활성화 (OC-SORT에 이미 BYTE 블록 존재 → 플래그만).
- 그리드서치 결과: **matching IoU threshold = 0.25**, **2·3단계 threshold 감소량 = 0.08**, **track(고신뢰) confidence threshold = 0.25**.

---

## 4. 하이퍼파라미터 요약

| 항목 | 값 | 위치 |
|---|---|---|
| EMA 계수 `α` | **0.8** | `KalmanBoxTracker.ema_alpha` |
| 박스 확대 배율 `expand_scale` | **2.0** | `expanded_diou_batch` / `OCSort` |
| 매칭 IoU(유사도) threshold | **0.25** | `OCSort.iou_threshold` |
| 2·3단계 threshold 감소량 | **0.08** | `OCSort.thresh_decrement` (신규) |
| track 고신뢰 confidence threshold | **0.25** | `OCSort.det_thresh` |
| 기본 유사도 함수 | `expanded_diou` | `OCSort.asso_func` |
| ByteTrack 사용 | `True` | `OCSort.use_byte` |
| `delta_t` (OCM 참조창) | 3 (원본 유지) | `OCSort.delta_t` |

---

## 5. 구현 원칙 / 제약

- **후방호환 유지**: 새 동작은 인자/플래그로 켜고, 기본값만 SMOT4SB용으로 바꾼다. 기존 `iou/diou/...` 유사도와 non-byte 경로가 깨지지 않아야 한다.
- **공개 인터페이스 보존**: `OCSort.update(output_results, img_info, img_size)` 시그니처와 반환 형식(`[x1,y1,x2,y2,id]`)을 바꾸지 않는다.
- **최소 변경**: 리팩터링을 남발하지 말고, 위에서 지정한 지점만 정확히 수정한다.
- **의존성 추가 금지**: numpy/scipy/lap 외 새 패키지 도입 금지.
- **주석**: 각 개조 지점에 `# [SMOT4SB]` 태그와 근거(수식 번호)를 한 줄 남긴다.
- **공식 repo 대조**: 애매한 세부(EMA 정규화 여부, 감싸는 박스 계산, threshold 적용 단계)는 반드시 공식 구현과 대조해 결정한다.

---

## 6. 검증 전략

> **실행은 전부 사용자가 직접 한다.** Claude Code는 아래 검증용 스크립트를 **작성만** 하고, 트래커/스크립트를 **실행하지 않는다.** (참고 구현 조회·clone 같은 읽기 작업은 허용.)

### 6.1 1차 검증 — GT 박스로 트래킹 정성 확인 (지금 단계, 정량 평가 없음)

**아직 SO-HOTA 등 정량 지표는 계산하지 않는다.** 먼저 **검출기를 배제**하고, SMOT4SB **GT 바운딩 박스를 검출 결과인 척 트래커에 그대로 입력**해서, 우리가 고친 **연관(association) 로직만 격리 검증**한다.

- **이유**: GT 박스를 넣으면 검출 오차가 0이므로, 트래킹이 깨진다면 원인은 무조건 우리가 개조한 association에 있다. 개조가 정상 동작하는지 보는 가장 깔끔한 첫 점검이다.
- **GT 박스 입력 방법**:
  1. SMOT4SB 어노테이션(COCO 포맷)에서 한 개 비디오 시퀀스를 로드한다. **어노테이션 JSON 스키마를 직접 열어** bbox 형식과 **track/instance id 필드명, 프레임(image) 순서**를 확인한다. (COCO bbox는 보통 `[x, y, w, h]` → `[x1,y1,x2,y2]=[x, y, x+w, y+h]`로 변환. 정확한 스키마·정렬은 baseline repo `IIM-TTIJ/MVA2025-SMOT4SB`의 데이터로더를 참고.)
  2. 프레임 순서대로, 각 프레임의 GT 박스를 `[x1, y1, x2, y2, 1.0]`(score=1.0) 형태로 만들어 `tracker.update(dets, img_info, img_size)`에 투입한다.
  3. 트래커가 프레임마다 반환하는 `[x1,y1,x2,y2,id]`를 수집한다.
- **정성 확인 방법**(택1 이상, 지표 계산 X):
  - **시각화**: 원본 프레임 위에 박스+트래커 ID를 오버레이해 영상/이미지로 저장 → 같은 새가 프레임이 넘어가도 **같은 ID(같은 색)를 유지**하는지 눈으로 확인. 궤적(중심점 경로)을 색으로 그려도 좋다.
  - **간단 로그**: GT track id ↔ 트래커 출력 id 대응을 프레임별로 출력해, 한 객체의 트래커 id가 자주 바뀌는지(=ID switch) 스팟체크.
- **봐야 할 것**: (1) 같은 객체가 프레임 간 동일 ID 유지, (2) ID switch/깜빡임이 드묾, (3) 몇 프레임 겹침이 사라져도(작은 새 특성상) 트랙이 끊기지 않고 이어짐. 원본 OC-SORT(IoU) 대비 개조본(expanded_diou)에서 이 3가지가 개선되면 성공 신호.

### 6.2 (선택) 데이터 없는 합성 스모크 테스트

데이터 준비 전이라도 돌릴 수 있는 최소 점검. 프레임 간 박스가 서로 겹치지 않도록 등속 이동시키는 가짜 시퀀스를 만들어, 원본(IoU)은 트랙이 끊기지만 개조 유사도(`expanded_diou`)는 동일 ID를 유지함을 `assert`로 보인다. (역시 **작성만**, 실행은 사용자.)

### 6.3 2차 검증 — 정량 평가 (나중 단계, 지금은 하지 않음)

GT 박스 정성 확인이 통과한 뒤에, 사용자가 별도로 진행한다. 참고로 논문 목표 수치는 아래와 같다 (SMOT4SB public test, **YOLOv8-L 검출기 기준** — 검출기가 다르면 절대값은 달라지고 **증분 방향(단조 증가)**으로만 대조).

| 단계 | SO-HOTA | SO-DetA | SO-AssA |
|---|---|---|---|
| Default (원본 OC-SORT) | 44.20 | 46.09 | 42.53 |
| + EMA | 47.92 | 48.02 | 48.01 |
| + BBox Expansion | 51.39 | 51.43 | 51.49 |
| + Dist Penalty (완성) | **55.21** | 51.76 | 59.08 |

---

## 7. 실행 / 테스트 (스크립트는 작성만, 실행은 사용자)

이 저장소의 트래커는 라이브러리로 쓰인다:
```python
from trackers.ocsort_tracker.ocsort import OCSort
tracker = OCSort(det_thresh=0.25, iou_threshold=0.25,
                 asso_func="expanded_diou", use_byte=True)
online_targets = tracker.update(dets, img_info, img_size)  # dets: [N,5]=[x1,y1,x2,y2,score]
```

- **GT 박스 정성 확인 스크립트**(§6.1)를 작성한다. 요구사항:
  - CLI 인자로 어노테이션 경로 / 이미지 디렉터리 / 출력 디렉터리 / (선택) 시퀀스 이름을 받는다.
  - 원본 vs 개조 유사도를 바꿔 실행할 수 있게 `--asso-func` 등 스위치를 둔다.
  - 출력: 박스+ID 오버레이 영상/이미지 (그리고/또는) 궤적 플롯, 프레임별 ID 대응 로그.
  - **정량 지표(SO-HOTA/HOTA)는 계산하지 않는다.**
  - 스크립트 상단에 사용법(예시 실행 커맨드)과 "무엇을 눈으로 확인해야 하는지"를 주석으로 적는다.
- 저장소에 기존 빌드/데모/평가 스크립트가 있으면(예: `tools/`) 먼저 찾아 사용법을 파악하고 이 절에 정리하되, **실행은 사용자에게 맡긴다.**
- Claude Code는 위 스크립트/테스트를 **실행하지 않는다.** 작성 완료 후, 사용자가 그대로 복사해 돌릴 수 있는 실행 커맨드와 기대 출력만 안내한다.

---

## 8. 참고 자료

- 챌린지 논문: *MVA 2025 Small Multi-Object Tracking for Spotting Birds Challenge: Dataset, Methods, and Results* (arXiv:2507.12832) — §7.1 DL Team, Table 6.
- DL Team 논문: arXiv:2507.12087 — §3.2 Tracker, Eq. 3.1/3.2, §4.2 Implementation Details, Table 4.
- 공식 구현: https://github.com/Salvatore-Love/YOLOv8-SMOT
- OC-SORT 원본: https://github.com/noahcao/OC_SORT