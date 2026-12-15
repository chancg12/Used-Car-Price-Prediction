# Used Car Price Prediction (중고차 가격 예측)

기계학습실습 과제로 수행한 중고차 가격 예측(Used Car Price Prediction) 프로젝트입니다.
다양한 트리 기반 모델과 스태킹(Stacking) 앙상블을 기반으로 모델 예측을 실시하였습니다. 평가는 R2_score, MAE로 진행했습니다.
추가적으로 모델을 바꾸지 않고 데이터만 정제하여 성능 향상을 시도했습니다. 
데이터 정제 및 특성 공학(Feature Engineering), 타겟 변수 로그 변환을 단계적으로 적용하여 예측 성능을 개선했습니다.

====================================================================

# 1. 파일 구성

실행에 필요한 모든 파일이 포함되어 있습니다.

- Used_Car_Price_Prediction.ipynb : 데이터 전처리, 특성 공학, 모델 학습 및 평가가 포함된 전체 실행 코드 (Google Colab 환경)
- Used-Car-Price_data.csv : 학습 및 테스트에 사용되는 원본 데이터셋 (총 6,019개 샘플)
- README.md : 프로젝트 설명 및 Colab 실행 가이드
- 데이터는 Kaggle의 Used Cars Price Prediction의 train 데이터를 활용했습니다.
- https://www.kaggle.com/datasets/avikasliwal/used-cars-price-prediction
- 
====================================================================

# 2. Google Colab 실행 방법

본 코드는 별도의 로컬 환경 설정 없이 Google Colab에서 바로 실행할 수 있도록 작성되었습니다.

[사전 준비: 파일 다운로드]
1. 본 GitHub 페이지 상단의 초록색 [Code] 버튼을 누른 뒤 [Download ZIP]을 클릭하여 압축을 풀거나, 아래 두 파일을 개별 다운로드합니다. 혹은 파일을 개별로 다운로드합니다.
   - Used_Car_Price_Prediction.ipynb
   - Used-Car-Price_data.csv

[Colab 업로드 및 실행 순서]
1. Google Drive에 접속하여 로그인합니다.
2. Drive에 다운로드한 'Used_Car_Price_Prediction.ipynb' 파일을 업로드합니다.
3. 파일을 열고 실행하면 됩니다.
4. Colab 상단 메뉴에서 [런타임] -> [모두 실행]을 클릭합니다.
5. 코드가 위에서부터 순차적으로 실행되며 모든 전처리 및 모델 학습 결과(R2, MAE)가 출력됩니다. 실행 시간은 어느 정도 걸립니다.

[실행 시 참고 및 주의사항]
- Google Colab 설치가 필요합니다.
- 기본적으로 코드에서 데이터를 불러올 때, Github에서 raw 주소를 불러오기 때문에 즉시 실행이 가능할 수 있지만 오류가 발생할 경우 데이터를 직접 받아서 드라이브 업로드 후 경로를 입력해주세요.
- 만약 Google Drive에 파일을 넣고 실행하실 경우, 코드 상단의 데이터 로드 부분 경로를 본인 드라이브 경로로 수정해야 합니다.
- 사용된 주요 라이브러리(pandas, numpy, scikit-learn, xgboost, lightgbm)는 Google Colab에 기본 설치되어 있지만, catboost의 경우 pip install 과정이 필요합니다. 코드 내에 포함되어 있습니다.
- 런타임이 재시작되거나 세션이 만료된 경우 전체가 초기화되므로 모두 재실행 해주세요.
- 코드에는 주석으로 설명이 되어있습니다.
  
====================================================================

# 3. 프로젝트 및 데이터 개요

- 목표 : 차량의 연식, 주행거리, 연비, 배기량, 출력, 브랜드 등 12개 정보를 바탕으로 중고차 판매 가격(Price)을 예측하는 회귀 모델 구축
- 데이터셋 : Used-Car-Price_data.csv (총 6,019개 샘플, 12개 입력 특성 + 1개 타겟 변수)
- 데이터 분할 : 학습 데이터 80% (4,815개) / 테스트 데이터 20% (1,204개), 재현성을 위해 random_state=42 고정
- 결측치 처리 : 결측치는 범주형은 'Missing', 수치형은 -1로 일괄 처리하였습니다. 결측치가 포함된 계산은 모두 결측치로 나타냈습니다.

[주요 변수 설명]
- Name : 차량 모델명 (범주형)
- Location : 차량 판매 지역 (범주형)
- Year : 출시 연식, 1998 ~ 2019 (수치형)
- Kilometers_Driven : 누적 주행거리, km 단위 (수치형)
- Fuel_Type : 연료 유형 (범주형)
- Transmission : 변속기 종류 - Manual, Automatic (범주형)
- Owner_Type : 이전 소유주 이력 (범주형)
- Mileage : 연비, kmpl 또는 km/kg 단위 포함 문자열 (결측치 및 0.0 이상치 존재)
- Engine : 배기량, CC 단위 포함 문자열
- Power : 최대 출력, bhp 단위 포함 문자열 ('null bhp' 등 결측 문자열 존재)
- Seats : 좌석 수 (수치형, 결측치 42개 존재)
- New_Price : 동일 모델 신차 가격, Lakh 또는 Cr 단위 포함 문자열 (1 Cr = 100 Lakh, 결측치 다수 존재)
- Price : 중고차 판매 가격, Lakh 단위 (예측 대상 타겟 변수)
- 결측치 : 5311

# 3-1. 특성 공학
[새로운  추가 변수 및 수정]
- Mileage_unit : 연비의 단위 (범주형)
- Mileage : 연비 , 0.0은 결측치로 바꿈 (수치형)
- Engine : 단위를 없애고 수치만 남김 (수치형)
- Power : 단위를 없애고 수치만 남김 (수치형)
- New_Price : 동일 모델 신차 가격, Lakh로 단위 통일 및 수치만 남김 (수치형)
- Brand : 자동차 이름의 앞 글자를 가져옴, 브랜드 이름 (범주형)
- Car_Age : 2020 - Year, 데이터 수집 연도와 자동차 연식을 빼서 자동차 연식을 구함 (수치형)
- Km_per_Year : Kilometers_Driven / (Car_Age + 1), 자동차 연식과 총 이동거리로 연당 이동 거리 구함, Km_per_Year 크기 조절을 위해 분모에 + 1 (수치형)
- Power_per_CC : Power / (Engine + 1), 엔진 효율, 안정성 추가를 위해 +1 해줌, 특이한 점은 +1을 해주었을 때 성능이 좋았음 (수치형)
- 결측치 : 5631 - 기존 대비 증가함

[실행 시 참고 및 주의사항]
- 
====================================================================

# 4. 코드 구조 및 단계별 성능 개선 과정

코드는 총 3단계의 실험 흐름으로 구성되어 있습니다.

[Step 1. Baseline Stacking Model]
- 내용 : 별도의 복잡한 전처리 없이 범주형 결측치는 'Missing', 수치형 결측치는 -1로 단순 대체한 뒤 스태킹 모델(base = XGBoost, LightGBM, ExtraTrees, catboost 조합, fianl=Ridge) 학습
- 평가 결과 : R2 = 0.8765 / MAE = 1.7081

[Step 2. 데이터 정제 및 특성 공학]
- 내용 : 문자열과 단위가 섞여 있던 수치를 정제하고 도메인 파생변수를 추가하여 입력 피처를 12개에서 17개로 확장
  1) 단위 분리 및 수치화
     - Mileage : 수치와 단위(kmpl, km/kg -> Mileage_unit) 분리 후 0.0 이상치를 결측치(NaN)로 처리
     - Engine, Power : 단위(CC, bhp) 제거 및 'null bhp' 등 비정상 문자열 결측 처리
     - New_Price : Lakh와 Cr 단위를 분리한 뒤 Lakh 기준으로 단위 통일 (Cr * 100)
  2) 도메인 기반 파생변수 생성
     - Brand : 차량명(Name)의 첫 단어에서 제조사 브랜드 추출
     - Car_Age : 기준 연도 대비 차량 연식 계산 (2020 - Year)
     - Km_per_Year : 연평균 주행거리 (Kilometers_Driven / (Car_Age + 1))
     - Power_per_CC : 배기량 대비 출력 비율 (Power / (Engine + 1))
- 평가 결과 : R2 = 0.9059 / MAE = 1.3528 (Baseline 대비 MAE 약 14.3% 개선)

[Step 3. 타겟 변수 로그 변환 (TransformedTargetRegressor)]
- 내용 : 가격(Price) 데이터의 꼬리가 긴 분포 특성을 완화하기 위해 np.log1p 변환 및 np.expm1 역변환 적용
- 평가 결과 : R2 = 0.9136 / MAE = 1.1952 (최종 최고 성능 달성)

