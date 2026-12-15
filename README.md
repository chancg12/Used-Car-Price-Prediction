# Used Car Price Prediction (중고차 가격 예측)

기계학습실습 과제로 수행한 중고차 가격 예측(Used Car Price Prediction) 프로젝트입니다.
다양한 트리 기반 모델과 스태킹(Stacking) 앙상블을 기반으로, 데이터 정제 및 특성 공학(Feature Engineering), 타겟 변수 로그 변환을 단계적으로 적용하여 예측 성능을 개선했습니다.

====================================================================

# 1. 저장소(Repository) 파일 구성

본 저장소에는 실행에 필요한 모든 파일이 포함되어 있습니다.

- Used_Car_Price_Prediction.ipynb : 데이터 전처리, 특성 공학, 모델 학습 및 평가가 포함된 전체 실행 코드 (Google Colab 환경)
- Used-Car-Price_data.csv : 학습 및 테스트에 사용되는 원본 데이터셋 (총 6,019개 샘플)
- README.md : 프로젝트 설명 및 Colab 실행 가이드

====================================================================

# 2. Google Colab 실행 방법 (필독)

본 코드는 별도의 로컬 환경 설정 없이 Google Colab에서 바로 실행할 수 있도록 작성되었습니다.
경로 오류 없이 한 번에 실행하기 위해 아래 순서를 그대로 따라 해주세요.

[사전 준비: 파일 다운로드]
1. 본 GitHub 페이지 상단의 초록색 [Code] 버튼을 누른 뒤 [Download ZIP]을 클릭하여 압축을 풀거나, 아래 두 파일을 개별 다운로드합니다.
   - Used_Car_Price_Prediction.ipynb
   - Used-Car-Price_data.csv

[Colab 업로드 및 실행 순서]
1. Google Colab(https://colab.research.google.com)에 접속하여 로그인합니다.
2. 상단 메뉴에서 [파일] -> [노트 업로드]를 클릭한 뒤, 다운로드한 'Used_Car_Price_Prediction.ipynb' 파일을 업로드합니다.
3. 노트북이 열리면 화면 왼쪽 사이드바에 있는 [폴더 모양 아이콘(파일)]을 클릭합니다.
4. 파일 창 상단의 [세션 저장소에 업로드 아이콘(종이에 위쪽 화살표)]을 클릭하여 'Used-Car-Price_data.csv' 파일을 업로드합니다.
   (주의: 별도의 하위 폴더를 만들지 말고, 기본 경로인 '/content/' 위치에 바로 업로드해야 합니다. 업로드 후 좌측 목록에 'Used-Car-Price_data.csv'가 보이면 정상입니다.)
5. Colab 상단 메뉴에서 [런타임] -> [모두 실행] (단축키: Ctrl + F9)을 클릭합니다.
6. 코드가 위에서부터 순차적으로 실행되며, 약 1~2분 내로 모든 전처리 및 모델 학습 결과(R2, MAE)가 출력됩니다.

[실행 시 참고 및 주의사항]
- Google Drive 마운트(drive.mount)는 사용하지 않으며, 세션 저장소 기본 경로('Used-Car-Price_data.csv')에서 데이터를 바로 불러옵니다.
- 만약 Google Drive에 파일을 넣고 실행하실 경우, 코드 상단의 데이터 로드 부분 경로를 본인 드라이브 경로(예: '/content/drive/MyDrive/Used-Car-Price_data.csv')로 수정해야 합니다.
- 사용된 주요 라이브러리(pandas, numpy, scikit-learn, xgboost, lightgbm)는 Google Colab에 기본 설치되어 있어 별도의 pip install 과정이 필요하지 않습니다.
- 런타임이 재시작되거나 세션이 만료된 경우, 세션 저장소의 csv 파일이 초기화되므로 3~4번 과정을 다시 진행해 주세요.

====================================================================

# 3. 프로젝트 및 데이터 개요

- 목표 : 차량의 연식, 주행거리, 연비, 배기량, 출력, 브랜드 등 12개 정보를 바탕으로 중고차 판매 가격(Price)을 예측하는 회귀 모델 구축
- 데이터셋 : Used-Car-Price_data.csv (총 6,019개 샘플, 12개 입력 특성 + 1개 타겟 변수)
- 데이터 분할 : 학습 데이터 80% (4,815개) / 테스트 데이터 20% (1,204개), 재현성을 위해 random_state=42 고정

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

====================================================================

# 4. 코드 구조 및 단계별 성능 개선 과정

코드는 총 3단계의 실험 흐름으로 구성되어 있습니다.

[Step 1. Baseline Stacking Model]
- 내용 : 별도의 복잡한 전처리 없이 범주형 결측치는 'Missing', 수치형 결측치는 -1로 단순 대체한 뒤 기본 스태킹 모델(XGBoost, LightGBM, ExtraTrees, RandomForest 조합) 학습
- 평가 결과 : R2 = 0.8765 / MAE = 1.7490

[Step 2. 데이터 정제 및 특성 공학 (Feature Engineering)]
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
- 평가 결과 : R2 = 0.8886 / MAE = 1.4981 (Baseline 대비 MAE 약 14.3% 개선)

[Step 3. 타겟 변수 로그 변환 (TransformedTargetRegressor)]
- 내용 : 가격(Price) 데이터의 우측 꼬리가 긴(Right-skewed) 분포 특성을 완화하기 위해 np.log1p 변환 및 np.expm1 역변환 적용
- 평가 결과 : R2 = 0.9028 / MAE = 1.2846 (최종 최고 성능 달성)
