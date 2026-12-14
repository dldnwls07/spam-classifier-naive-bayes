import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.preprocessing import LabelEncoder

import os
import json
import joblib

# 스크립트가 있는 폴더 기준으로 파일 경로를 잡음
current_directory = os.path.dirname(os.path.abspath(__file__))

# 1. 데이터 불러오기 (preprocess.py가 만든 정제 데이터 사용)
df = pd.read_csv(os.path.join(current_directory, 'data', 'spam_cleaned.csv'), encoding='utf-8-sig')

# 결측치 제거
df.dropna(subset=['Category', 'Message'], inplace=True)
df['Message'] = df['Message'].astype(str)


# 레이블 인코딩 ('ham' -> 0, 'spam' -> 1)
le = LabelEncoder()
df['Category'] = le.fit_transform(df['Category'])

X = df['Message']
y = df['Category']

# 2. 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. 텍스트 벡터화 (TF-IDF)
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. 모델 구축 (배깅 + 나이브 베이즈)
# 기본 모델: 다항분포 나이브 베이즈
base_model = MultinomialNB()

# 앙상블 모델: 배깅 분류기
# n_estimators: 10개의 나이브 베이즈 모델을 사용
# max_samples: 각 모델은 훈련 데이터의 80%를 사용 (복원 추출)
# n_jobs=-1: 모든 CPU 코어를 사용하여 병렬 처리
ensemble_model = BaggingClassifier(
    estimator=base_model,
    n_estimators=10,
    max_samples=0.8,
    random_state=42,
    n_jobs=-1
)

# 5. 모델 학습
ensemble_model.fit(X_train_vec, y_train)

# 6. 모델 평가
y_pred = ensemble_model.predict(X_test_vec)

# F1 스코어 및 정확도 계산
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted') # 가중 평균 F1 스코어

# 결과 출력
print("=== 나이브 베이즈 앙상블(배깅) 모델 평가 결과 ===")
print(f"정확도: {accuracy:.4f}")
print(f"F1 스코어 (가중 평균): {f1:.4f}\n")

print("상세 분류 리포트:")
# target_names를 LabelEncoder에서 가져옴
print(classification_report(y_test, y_pred, target_names=le.classes_))

# 7. 모델·벡터라이저·결과 저장 (predict.py, visualize.py에서 사용)
joblib.dump(vectorizer, os.path.join(current_directory, 'tfidf_vectorizer.joblib'))
joblib.dump(ensemble_model, os.path.join(current_directory, 'bagging_model.joblib'))
with open(os.path.join(current_directory, 'results.json'), 'w', encoding='utf-8') as f:
    json.dump({'NB + Bagging': {'accuracy': accuracy, 'f1_score': f1}}, f, ensure_ascii=False, indent=2)
print("모델 저장 완료: tfidf_vectorizer.joblib, bagging_model.joblib, results.json")
