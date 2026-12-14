"""스팸 분류 모델 학습·평가·저장.

예전 모델(TF-IDF 5,000단어 + 나이브 베이즈 배깅)과 개선한 모델을
같은 학습/테스트 분할에서 비교하고, 개선 모델을 파이프라인 하나로 저장합니다.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import BaggingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'data' / 'spam_cleaned.csv'
MODEL_PATH = BASE_DIR / 'spam_model.joblib'
RESULTS_PATH = BASE_DIR / 'results.json'
RANDOM_STATE = 42


def load_data():
    df = pd.read_csv(DATA_PATH, encoding='utf-8-sig').dropna(subset=['Category', 'Message'])
    X = df['Message'].astype(str)
    y = (df['Category'] == 'spam').astype(int)  # ham=0, spam=1
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def baseline_model():
    """2년 전 버전 그대로: 단어 1개 단위 TF-IDF(5,000개) + 나이브 베이즈 10개 배깅."""
    return Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', max_features=5000)),
        ('clf', BaggingClassifier(estimator=MultinomialNB(), n_estimators=10,
                                  max_samples=0.8, random_state=RANDOM_STATE, n_jobs=-1)),
    ])


def improved_model(X_train, y_train):
    """단어 1~2개 묶음 TF-IDF + 나이브 베이즈 1개.

    - 불용어는 전처리에서 이미 지웠으므로 TF-IDF에서 다시 지우지 않음
    - "free entry", "call now" 같은 두 단어 묶음(bigram)까지 특징으로 사용
    - sublinear_tf: 같은 단어가 여러 번 나와도 점수가 너무 커지지 않게 로그 스케일
    - 스무딩 값 alpha는 학습 데이터 안에서 5겹 교차검증으로 고름 (테스트 데이터는 건드리지 않음)
    """
    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ('clf', MultinomialNB()),
    ])
    search = GridSearchCV(
        pipe,
        {'clf__alpha': [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]},
        scoring='f1',  # 스팸 클래스 F1: 놓치는 스팸과 잘못 잡는 정상 문자를 같이 고려
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"교차검증으로 고른 alpha: {search.best_params_['clf__alpha']}")
    return search.best_estimator_


def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    scores = {
        'accuracy': accuracy_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred, average='weighted'),
        'spam_recall': recall_score(y_test, y_pred),
    }
    print(f'\n=== {name} ===')
    print(f"정확도 {scores['accuracy']:.4f} | F1(가중 평균) {scores['f1_score']:.4f} "
          f"| 스팸 재현율 {scores['spam_recall']:.4f}")
    print(classification_report(y_test, y_pred, target_names=['ham', 'spam'], digits=3))
    return scores


def main():
    X_train, X_test, y_train, y_test = load_data()
    print(f'학습 {len(X_train)}건 / 테스트 {len(X_test)}건')

    baseline = baseline_model().fit(X_train, y_train)
    improved = improved_model(X_train, y_train)

    results = {
        'Before (NB + Bagging)': evaluate('예전 모델 (NB + 배깅)', baseline, X_test, y_test),
        'After (bigram NB)': evaluate('개선 모델 (bigram TF-IDF + NB)', improved, X_test, y_test),
    }

    # 벡터라이저와 모델을 파이프라인 하나로 저장 → predict.py는 파일 하나만 불러오면 됨
    joblib.dump(improved, MODEL_PATH)
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n저장 완료: {MODEL_PATH.name}, {RESULTS_PATH.name}')


if __name__ == '__main__':
    main()
