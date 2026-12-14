# 스팸 문자 분류기 (나이브 베이즈 + 배깅)

영어 SMS 메시지가 스팸인지 정상(ham)인지 분류하는 머신러닝 프로젝트입니다.
고등학교 확률과 통계 세특 탐구로, 베이즈 정리가 실제 스팸 필터에 어떻게 쓰이는지 확인하려고 만들었습니다.

## 결과

| 항목 | 값 |
|---|---|
| 정확도 | 0.9719 |
| F1 (가중 평균) | 0.9703 |
| 스팸 정밀도 / 재현율 | 1.00 / 0.77 |

테스트 데이터 1,031건 기준 (`random_state=42`, 8:2 분할). 스팸이라고 판단한 것은 모두 맞았지만, 스팸 4건 중 1건 정도는 놓칩니다.

## 쓴 기술

- Python, pandas
- scikit-learn: TF-IDF 벡터화, Multinomial Naive Bayes, BaggingClassifier (10개 모델 앙상블)
- NLTK: 불용어 제거, Porter 스테밍
- matplotlib, seaborn, wordcloud: 시각화

## 처리 과정

1. `preprocess.py`: 소문자 변환, URL·이메일·전화번호·숫자를 `_URL_` 같은 토큰으로 바꾸기, 특수문자·불용어 제거, 스테밍, 중복 제거
2. `nb.py`: TF-IDF(최대 5,000단어)로 벡터화 → 나이브 베이즈 10개를 배깅으로 묶어 학습 → 평가 후 모델 저장
3. `predict.py`: 저장된 모델로 직접 입력한 문장을 분류
4. `visualize.py`: 스팸/정상 비율 그래프, 단어 구름, 성능 그래프 저장

## 실행 방법

```bash
pip install -r requirements.txt
python nb.py         # 학습 + 평가 + 모델 저장
python predict.py    # 문장 입력해서 분류해 보기
python visualize.py  # 그래프 이미지 저장
```

전처리를 처음부터 다시 하려면 원본 `spam.csv`(SMS Spam Collection, Kaggle 버전, 열 이름 v1·v2)를 `data/`에 넣고 `python preprocess.py`를 실행하세요.
이 저장소에는 전처리가 끝난 `data/spam_cleaned.csv`가 들어 있어서 바로 학습할 수 있습니다.

## 데이터 출처

UCI Machine Learning Repository의 SMS Spam Collection 데이터셋 (Almeida & Hidalgo, 2011)

## 내가 맡은 역할

<!-- 우진이 채울 칸: 개인 프로젝트인지, 어떤 부분을 직접 했는지 -->
- (작성 예정)

## 정리하면서 바꾼 점

- `nb.py`가 학습한 모델을 저장하지 않아서 `predict.py`가 동작하지 않던 문제를 고쳤습니다. 이제 `nb.py`가 `tfidf_vectorizer.joblib`, `bagging_model.joblib`, `results.json`을 저장합니다.
- `nb.py`가 원본 대신 전처리된 데이터를 쓰도록 맞췄습니다. `predict.py`도 같은 전처리를 하므로 학습과 예측 조건이 같아졌습니다.
- 데이터 파일을 `data/` 폴더로 옮겼습니다.
