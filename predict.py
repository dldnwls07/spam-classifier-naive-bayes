import joblib
import os
import sys
import io
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# NLTK 데이터 확인 (필요시 다운로드)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# 텍스트 전처리 함수 (preprocess.py와 동일)
def clean_text(text):
    # 1. 소문자 변환
    text = text.lower()

    # 2. URL 대체
    text = re.sub(r'http\S+|www\S+|https\S+', '_URL_', text)

    # 3. 이메일 주소 대체
    text = re.sub(r'\S*@\S*\s?', '_EMAIL_', text)

    # 4. 전화번호 대체
    text = re.sub(r'\b(?:\+?(\d{1,3}))?[-. (]*(\d{3})[-. )]*(\d{3})[-. ]*(\d{4})\b', '_PHONE_', text)
    text = re.sub(r'\b\d{10,12}\b', '_PHONE_', text)

    # 5. 숫자 대체
    text = re.sub(r'\d+', '_NUMBER_', text)

    # 6. 구두점 및 특수 문자 제거
    text = re.sub(r'[^a-zA-Z_ ]', '', text)

    # 7. 불용어 제거
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    text = ' '.join(words)

    # 8. 스테밍
    ps = PorterStemmer()
    words = text.split()
    words = [ps.stem(word) for word in words]
    text = ' '.join(words)
    
    # 9. 여러 공백을 단일 공백으로 축소
    text = re.sub(r'\s+', ' ', text).strip()

    return text

# 현재 스크립트 파일의 디렉토리 경로
current_directory = os.path.dirname(os.path.abspath(__file__))

# 저장된 모델 및 벡터라이저 파일 경로
vectorizer_path = os.path.join(current_directory, 'tfidf_vectorizer.joblib')
model_path = os.path.join(current_directory, 'bagging_model.joblib')

# 모델 및 벡터라이저 로드
try:
    vectorizer = joblib.load(vectorizer_path)
    model = joblib.load(model_path)
    print("모델과 벡터라이저를 성공적으로 로드했습니다.")
except FileNotFoundError:
    print("오류: 모델 또는 벡터라이저 파일을 찾을 수 없습니다. nb.py를 먼저 실행하여 모델을 학습하고 저장해주세요.")
    exit()

# 예측 함수
def predict_spam(message):
    # 메시지 전처리 (훈련 시와 동일한 전처리 적용)
    processed_message = clean_text(message)
    print(f"전처리 전: {message}")
    print(f"전처리 후: {processed_message}")
    
    # 벡터화
    message_vec = vectorizer.transform([processed_message])
    
    # 예측
    prediction = model.predict(message_vec)
    
    # 예측 결과 반환 (0: ham, 1: spam)
    if prediction[0] == 0:
        return "Ham (정상 메시지)"
    else:
        return "Spam (스팸 메시지)"

if __name__ == "__main__":
    print("\n--- 영어 스팸 메시지 분류기 ---")
    print("분류하고 싶은 영어 메시지를 입력하세요. (종료하려면 'exit' 입력)")
    
    while True:
        user_input = input("\n메시지 입력: ")
        if user_input.lower() == 'exit':
            print("분류기를 종료합니다.")
            break
        
        result = predict_spam(user_input)
        print(f"분류 결과: {result}")
