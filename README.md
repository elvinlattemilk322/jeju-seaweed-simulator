# 제주 갯녹음 복원 시뮬레이션 시스템

## 전체 시스템 구조

```
jeju_seaweed_sim/
├── app.py               # Streamlit 메인 앱 (UI + 시각화)
├── requirements.txt     # 의존성 라이브러리
├── models/
│   ├── scoring.py       # 환경 적합도 계산 (가우시안 반응 곡선)
│   ├── dynamics.py      # 포자 집단 동태 시뮬레이션
│   └── ml_model.py      # (향후) 머신러닝 예측 모듈
├── data/
│   ├── regions.json     # 제주 해역별 환경 데이터
│   ├── species.json     # 해조류 종별 최적 조건
│   └── surfaces.json    # 기질 물성 데이터
└── README.md
```

---

## 필요한 Python 라이브러리

| 라이브러리     | 용도                              | 버전       |
|--------------|-----------------------------------|-----------|
| streamlit    | 웹 UI 프레임워크                   | ≥1.35     |
| numpy        | 수치 계산, 확률 모델                | ≥1.24     |
| pandas       | 데이터 처리, 시계열 저장             | ≥2.0      |
| plotly       | 인터랙티브 시각화 (히트맵, 차트 등)   | ≥5.18     |
| scipy        | 통계 분포, 최적화                   | ≥1.11     |
| scikit-learn | 머신러닝 확장 (향후)                | ≥1.3      |
| matplotlib   | 정적 플롯, 현미경 이미지 오버레이     | ≥3.7      |

---

## 데이터 구조 설계

### 환경 변수 (env dict)
```python
env = {
    "ph":    8.1,   # 수소이온농도 (7.0–9.0)
    "temp":  16.0,  # 수온 °C (5–32)
    "light": 250,   # 광량 μmol/m²/s (20–600)
    "sal":   33.8,  # 염분 PSU (27–38)
    "do":    6.8,   # 용존산소 mg/L (2–14)
    "N":     12,    # 질소 농도 μM (1–80)
    "P":     0.8,   # 인 농도 μM (0.1–6)
    "flow":  15,    # 유속 cm/s (0–80)
}
```

### 해조류 종 파라미터
```python
SPECIES_PARAMS = {
    "미역 (Undaria pinnatifida)": {
        "ph_opt":    8.1,   # 최적 pH
        "ph_tol":    0.5,   # 허용 편차 (가우시안 σ)
        "temp_opt":  13,    # 최적 수온 °C
        "temp_tol":  5,
        "light_opt": 220,   # 최적 광량
        "light_tol": 120,
        "sal_opt":   33.5,
        "sal_tol":   2.5,
        "do_min":    5.0,   # DO 최소 임계치
        "germ_base": 0.78,  # 기저 발아율
        "settle_base":0.68, # 기저 정착률
        "grow_base": 1.85,  # 기저 성장률 mm/day
    },
    # ... 감태, 다시마, 모자반
}
```

### 기질(표면) 파라미터
```python
SURFACE_PARAMS = {
    "현무암 (Basalt)": {
        "roughness":      0.72,  # 표면 거칠기 (0–1)
        "hydrophilicity": 0.62,  # 친수성 (0–1)
        "porosity":       0.48,  # 다공성 (0–1)
        "biofilm":        0.55,  # 바이오필름 친화도
        "settle_mult":    1.15,  # 정착률 보정 승수
        "grow_mult":      1.10,  # 성장률 보정 승수
    },
    # ...
}
```

---

## 시뮬레이션 알고리즘 설계

### 1. 환경 적합도 계산 (가우시안 반응 곡선)

```
f(v) = exp( -0.5 × ((v - v_opt) / σ)² )
```

각 환경 변수에 대해 종 특이적 최적값(v_opt)과 허용 편차(σ)를 적용하며,
문헌에서 도출한 가중치로 종합 환경 점수를 산출합니다:

```
env_score = 0.22·pH + 0.20·Temp + 0.18·Light + 0.12·Sal
           + 0.12·DO + 0.10·Nutrient + 0.06·Flow
```

### 2. 정착률 계산

```
settlement_rate = settle_base × env_score × surface_multiplier
germination_rate = germ_base × env_score
```

### 3. 포자 집단 동태 (확률적 이산 모델)

매 시간 스텝(Day)마다 포아송 과정으로 전이:

```
ΔN_settling  ~ Binomial(N_free,     p_settle(d))
ΔN_settled   ~ Binomial(N_settling, p_germinate)
ΔN_dead      ~ Binomial(N_settling - ΔN_settled, p_fail)
```

정착 성공 확률 p_settle(d)은 바이오필름 성숙도에 따라 시간과 함께 증가합니다.

### 4. 성장 모델 (로지스틱)

```
L(t+1) = K / (1 + (K/L(t) - 1) × exp(-r))
```
- K: 환경 수용력 (mm)
- r: 현재 환경·기질 조건 기반 성장률

---

## UI 구성 (5탭 구조)

1. **📈 시간별 성장 시뮬레이션** — 포자 집단 동태 + 엽장 성장 곡선 + 일별 정착률 바 차트
2. **🔥 환경 조건 히트맵** — pH×수온, 광량×염분 조합별 정착률 컬러맵
3. **🌐 해역별 비교** — 북촌/신창/사계/온평 환경 조건 및 복원 가능성 비교 (레이더 + 막대)
4. **🪨 기질별 비교** — 현무암/콘크리트/알긴산/키토산/세라믹/PVC 성능 비교 (스파이더 차트)
5. **📊 환경 인자 분석** — 인자별 적합도 막대 + 민감도 분석 (±20% 변화)

---

## 실행 방법

```bash
# 설치
pip install -r requirements.txt

# 실행
streamlit run app.py
```

---

## 향후 머신러닝 확장 방향

### 1단계: 현미경 이미지 분석 연동
```python
# OpenCV / scikit-image 기반 포자 계수
from skimage import measure, filters
import cv2

def analyze_microscopy_image(img_path: str) -> dict:
    """현미경 이미지에서 포자 수, 발아율, 엽장 자동 측정."""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    thresh = filters.threshold_otsu(img)
    binary = img > thresh
    labels = measure.label(binary)
    props  = measure.regionprops(labels)
    spore_count = len(props)
    germinated  = [p for p in props if p.major_axis_length > 20]
    return {
        "total_spores": spore_count,
        "germinated":   len(germinated),
        "germination_rate": len(germinated) / max(spore_count, 1),
        "mean_length_px": np.mean([p.major_axis_length for p in germinated]) if germinated else 0,
    }
```

### 2단계: 랜덤 포레스트 예측 모델
```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# 실측 데이터로 학습
# Features: [pH, temp, light, sal, do, N, P, flow, surface_code, species_code]
# Target:   settlement_rate (실측값)

rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
rf.fit(X_train, y_train)

# 특성 중요도 → 어느 환경 변수가 가장 영향이 큰지
importances = pd.Series(rf.feature_importances_, index=feature_names)
```

### 3단계: 시계열 예측 (LSTM)
```python
import tensorflow as tf

# 연속 환경 모니터링 데이터 → 정착률 시계열 예측
# Input: 30일 이동 윈도우 환경 데이터
# Output: 다음 7일 정착률 예측
```

### 4단계: 강화학습 기반 복원 전략 최적화
- 기질 배치 위치, 포자 방류 시기, 코팅 종류 최적 조합 탐색
- 환경 제약 조건 하에서 복원 효율 최대화

---

## 참고 문헌 (가중치 근거)

- Kim, J. et al. (2020). pH effects on Undaria pinnatifida gametophyte germination. *J. Phycol.*
- Lee, S. et al. (2019). Ecklonia cava restoration in Jeju Marine Ecosystem. *Ocean. Polar Res.*
- NIFS (2022). 제주 해역 갯녹음 현황 및 복원 연구 보고서.
- 공공데이터포털 해양환경측정망 (클로로필, pH, DO, 영양염 데이터).
