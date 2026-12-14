# 스팸 문자 분류기 (나이브 베이즈)

영어 SMS 메시지가 스팸인지 정상(ham)인지 분류하는 머신러닝 프로젝트입니다.
고등학교 확률과 통계 세특 탐구로, 베이즈 정리가 실제 스팸 필터에 어떻게 쓰이는지 확인하려고 만들었습니다.

## 결과

테스트 데이터 1,031건 기준 (`random_state=42`, 8:2 층화 분할). 같은 데이터·같은 분할에서 처음 버전과 개선 버전을 비교했습니다.

| 항목 | 처음 버전 (NB + 배깅) | 개선 버전 (bigram NB) |
|---|---|---|
| 정확도 | 0.970 | **0.990** |
| F1 (가중 평균) | 0.968 | **0.990** |
| 스팸 재현율 (스팸을 잡아낸 비율) | 0.758 | **0.953** |
| 스팸 정밀도 (스팸이라 한 것 중 맞은 비율) | 1.000 | 0.968 |

![모델 성능 비교](docs/model_performance_comparison.png)

처음 버전은 스팸 4건 중 1건을 놓쳤는데, 개선 버전은 스팸 128건 중 122건을 잡습니다.
대신 정상 문자 903건 중 4건을 스팸으로 잘못 분류합니다. 분할을 다른 시드(0, 1, 2, 3, 7)로 바꿔도 정확도 0.98~0.99, 스팸 재현율 0.91~0.95로 비슷하게 나왔습니다.

## 쓴 기술

- Python, pandas
- scikit-learn: TF-IDF 벡터화(단어 1~2개 묶음), Multinomial Naive Bayes, Pipeline, GridSearchCV(교차검증)
- NLTK: 불용어 제거, Porter 스테밍
- matplotlib, seaborn, wordcloud: 시각화

## 처리 과정

1. `text_utils.py`: 전처리 함수 `clean_text`. 소문자 변환, URL·이메일·전화번호·숫자를 `_url_` 같은 토큰으로 바꾸기, 특수문자·불용어 제거, 스테밍
2. `preprocess.py`: 원본 데이터에서 중복·결측치를 지우고 `clean_text`를 적용해 `data/spam_cleaned.csv` 저장
3. `nb.py`: 처음 버전 모델과 개선 모델을 같은 분할에서 학습·평가하고, 개선 모델을 `spam_model.joblib` 하나로 저장
4. `predict.py`: 저장된 모델로 직접 입력한 문장을 분류하고 스팸 확률을 보여줌
5. `visualize.py`: 스팸/정상 비율 그래프, 단어 구름, 성능 비교 그래프 저장

## 실행 방법

```bash
pip install -r requirements.txt
python nb.py                                   # 학습 + 평가 + 모델 저장
python predict.py                              # 문장을 하나씩 입력해서 분류
python predict.py "WINNER! Claim your prize"   # 한 문장만 바로 분류
python visualize.py                            # 그래프 이미지 저장
```

전처리를 처음부터 다시 하려면 원본 `spam.csv`(SMS Spam Collection)를 `data/`에 넣고 `python preprocess.py`를 실행하세요.
열 이름이 `v1, v2`인 Kaggle 버전과 `Category, Message`인 버전 둘 다 읽습니다.
이 저장소에는 전처리가 끝난 `data/spam_cleaned.csv`가 들어 있어서 바로 학습할 수 있습니다.

## 데이터 출처

UCI Machine Learning Repository의 SMS Spam Collection 데이터셋 (Almeida & Hidalgo, 2011)

## 내가 맡은 역할

<!-- 우진이 채울 칸: 개인 프로젝트인지, 어떤 부분을 직접 했는지 -->
- (작성 예정)

## 개선하면서 바꾼 점

**성능**
- 단어 하나씩만 보던 TF-IDF를 단어 2개 묶음(bigram)까지 보도록 바꿨습니다. "free entry", "claim prize"처럼 붙어 다니는 표현이 스팸을 잘 구분해 줍니다.
- `sublinear_tf`로 같은 단어가 반복돼도 점수가 과하게 커지지 않게 했습니다.
- 나이브 베이즈의 스무딩 값(alpha)을 기본값 1.0 대신 학습 데이터 안에서 5겹 교차검증으로 골랐습니다(0.03). 테스트 데이터는 고르는 데 쓰지 않았습니다.
- 배깅(나이브 베이즈 10개)은 빼고 1개만 씁니다. 나이브 베이즈는 원래 분산이 작은 모델이라 배깅 효과가 거의 없었고, 오히려 각 모델이 데이터의 80%만 봐서 성능이 조금 떨어졌습니다.
- 이미 불용어를 지운 데이터에 TF-IDF가 불용어를 한 번 더 지우던 부분과, 단어 수를 5,000개로 자르던 제한을 없앴습니다.

**코드 구조**
- `preprocess.py`와 `predict.py`에 똑같이 복사돼 있던 전처리 함수를 `text_utils.py` 하나로 합쳤습니다. 학습과 예측의 전처리가 어긋날 일이 없습니다.
- 불용어 목록과 스테머를 문장마다 새로 만들던 것을 한 번만 만들도록 바꾸고 정규식을 미리 컴파일해서, 전처리가 약 6배 빨라졌습니다(5,157건 기준 2.4초 → 0.4초).
- 토큰으로 바꿀 때 앞뒤에 공백을 넣어서, 이메일 주소 뒤 단어가 토큰에 붙어 버리던 문제를 고쳤습니다.
- 벡터라이저와 모델을 scikit-learn `Pipeline` 하나로 묶어 파일 하나(`spam_model.joblib`)로 저장합니다.
- 윈도우에서만 되던 `ansi` 인코딩 대신 utf-8을 먼저 읽고 안 되면 latin1로 읽습니다. 맥·리눅스에서도 돌아갑니다.
- 파일 경로를 `pathlib`로 정리하고, 스크립트마다 `main()` 함수로 나눴습니다.
