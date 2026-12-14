# Used Car Price Prediction (중고차 가격 예측)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chancg12/Used-Car-Price-Prediction/blob/main/Used_Car_Price_Prediction.ipynb)

기계학습실습 과제로 수행한 **중고차 가격 예측(Used Car Price Prediction)** 프로젝트입니다.  
다양한 트리 기반 모델과 스태킹 앙상블(`StackingRegressor`), 도메인 기반 특성 공학(Feature Engineering), 그리고 타겟 변수 로그 변환(`TransformedTargetRegressor`)을 단계적으로 적용하여 예측 성능을 개선했습니다.

---

## 1. 프로젝트 개요

* **목표**: 차량의 연식, 주행거리, 연비, 배기량, 출력, 브랜드 등 주요 제원 정보를 바탕으로 중고차 판매 가격(`Price`, 단위: Lakh INR)을 예측하는 회귀 모델 구축
* **데이터셋**: `train-data.csv` (총 6,019개 샘플, 12개 입력 특성 + 1개 타겟 변수 `Price`)
* **데이터 분할**: 학습 데이터 80% (4,815개) / 테스트 데이터 20% (1,204개), `random_state=42`

---

## 2. 데이터 설명 및 주요 피처

| 컬럼명 | 설명 | 비고 |
| :--- | :--- | :--- |
| `Name` | 차량 모델명 | 브랜드명 추출에 활용 |
| `Location` | 차량 판매 지역 | 범주형 변수 |
| `Year` | 출시 연식 | 1998 ~ 2019 |
| `Kilometers_Driven` | 누적 주행거리 (km) | 수치형 변수 |
| `Fuel_Type` | 연료 유형 | CNG, Diesel, Petrol 등 |
| `Transmission` | 변속기 종류 | Manual, Automatic |
| `Owner_Type` | 이전 소유주 이력 | First, Second, Third 등 |
| `Mileage` | 연비 (`kmpl` / `km/kg`) | 단위 분리 및 수치화 |
| `Engine` | 배기량 (`CC`) | 단위 제거 및 수치화 |
| `Power` | 최대 출력 (`bhp`) | 단위 제거 및 수치화 |
| `Seats` | 좌석 수 | 결측치 42개 존재 |
| `New_Price` | 동일 모델 신차 가격 (`Lakh` / `Cr`) | 단위 통일 (`1 Cr = 100 Lakh`) |
| **`Price`** | **중고차 판매 가격 (`Lakh`)** | **예측 타겟 (Target)** |

---

## 3. 단계별 모델링 및 성능 개선 과정

### Step 1. Baseline Stacking Model
* **전처리**: 별도의 문자열 파싱 없이 범주형 결측치는 `'Missing'`, 수치형 결측치는 `-1`로 대체하여 기본 스태킹 모델 학습
* **성능**: $R^2 = 0.8765$, $\text{MAE} = 1.7490$

### Step 2. 데이터 정제 및 특성 공학 (Feature Engineering)
문자열로 혼합되어 있던 수치 데이터를 분리하고, 차량 가치를 반영하는 파생변수를 생성하여 입력 피처를 12개에서 17개로 확장했습니다.
1. **단위 분리 및 수치형 변환**:
   * `Mileage`: 수치와 단위(`kmpl`, `km/kg` $\rightarrow$ `Mileage_unit`) 분리 후, 이상치(`0.0`)를 결측치(`NaN`)로 처리
   * `Engine`, `Power`: 단위(`CC`, `bhp`) 제거 및 `'null bhp'` 등 비정상 문자열 결측 처리
   * `New_Price`: `Lakh`와 `Cr` 단위를 분리한 뒤 `Lakh` 기준으로 단위 통일 (`Cr * 100`)
2. **도메인 기반 파생변수 생성**:
   * `Brand`: 차량명(`Name`)의 첫 단어에서 제조사 브랜드 추출
   * `Car_Age`: 기준 연도 대비 차량 연식 계산 (`2020 - Year`)
   * `Km_per_Year`: 연평균 주행거리 (`Kilometers_Driven / (Car_Age + 1)`)
   * `Power_per_CC`: 배기량 대비 출력 비율 (`Power / (Engine + 1)`)
* **성능**: $R^2 = 0.8886$, $\text{MAE} = 1.4981$ (Baseline 대비 MAE 약 14.3% 감소)

### Step 3. 타겟 변수 로그 변환 (`TransformedTargetRegressor`)
* 가격(`Price`) 데이터의 우측 꼬리가 긴(Right-skewed) 분포 특성을 완화하기 위해 `np.log1p` 변환 및 `np.expm1` 역변환을 적용했습니다.
* **성능**: **$R^2 = 0.9028$, $\text{MAE} = 1.2846$** (최종 최고 성능 달성)

---

## 4. 모델 아키텍처 (Stacking Ensemble)

4종의 트리 기반 모델을 Base Estimators로 구성하고, 메타 모델(`final_estimator`)로 `RidgeCV`를 사용한 2-Fold Stacking 회귀 모델을 구축했습니다.

* **Base Models**:
  * **XGBoost** (`XGBRegressor`): `n_estimators=500`, `learning_rate=0.03`, `max_depth=5`, `subsample=0.8`, `enable_categorical=True`
  * **LightGBM** (`LGBMRegressor`): `n_estimators=500`, `learning_rate=0.03`, `num_leaves=31`, `subsample=0.8`
  * **CatBoost** (`CatBoostRegressor`): `iterations=700`, `learning_rate=0.04`, `depth=6`, `cat_features` 지정
  * **Extra Trees** (`ExtraTreesRegressor`): `ColumnTransformer` + `OrdinalEncoder` 파이프라인 결합
* **Meta Model**:
  * **RidgeCV**: `alphas=[0.1, 1.0, 10.0, 50.0, 100.0]`
* **Target Wrapper**:
  * **TransformedTargetRegressor**: `func=np.log1p`, `inverse_func=np.expm1`

---

## 5. 실험 결과 요약

| 단계 | 모델 구성 | 입력 피처 수 | $R^2$ Score | MAE (Lakh) |
| :--- | :--- | :---: | :---: | :---: |
| **Step 1** | Baseline Stacking (`XGB` + `LGB` + `Cat` + `ExtraTrees`) | 12 | 0.8765 | 1.7490 |
| **Step 2** | Feature Engineering + Stacking | 17 | 0.8886 | 1.4981 |
| **Step 3** | **Feature Engineering + Log Target + Stacking** | **17** | **0.9028** | **1.2846** |

---

## 6. 폴더 구조 및 실행 방법

### 폴더 구조
```text
Used-Car-Price-Prediction/
├── Used_Car_Price_Prediction.ipynb   # 데이터 탐색, 전처리, 모델링 및 평가 전체 노트북
├── train-data.csv                    # 중고차 학습 데이터셋
└── README.md                         # 프로젝트 설명 문서
