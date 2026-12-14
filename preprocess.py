import sys
import io
import pandas as pd
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# NLTK 데이터 다운로드 (필요한 경우)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("NLTK stopwords 데이터를 다운로드합니다...")
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("NLTK punkt 데이터를 다운로드합니다...")
    nltk.download('punkt')

# 스크립트가 있는 디렉토리로 작업 디렉토리 변경
os.chdir(os.path.dirname(os.path.abspath(__file__)))

print(f"현재 작업 디렉토리: {os.getcwd()}")

# 텍스트 전처리 함수 정의
def clean_text(text):
    # 1. 소문자 변환 (이미 수행되지만, 함수 내에서 다시 한번 보장)
    text = text.lower()

    # 2. URL 대체
    text = re.sub(r'http\S+|www\S+|https\S+', '_URL_', text)

    # 3. 이메일 주소 대체
    text = re.sub(r'\S*@\S*\s?', '_EMAIL_', text)

    # 4. 전화번호 대체 (일반적인 전화번호 패턴)
    text = re.sub(r'\b(?:\+?(\d{1,3}))?[-. (]*(\d{3})[-. )]*(\d{3})[-. ]*(\d{4})\b', '_PHONE_', text)
    text = re.sub(r'\b\d{10,12}\b', '_PHONE_', text) # 10-12자리 숫자 (공백 없는 경우)

    # 5. 숫자 대체
    text = re.sub(r'\d+', '_NUMBER_', text)

    # 6. 구두점 및 특수 문자 제거 (알파벳, 숫자, 플레이스홀더, 공백 제외)
    text = re.sub(r'[^a-zA-Z_ ]', '', text) # _는 플레이스홀더를 위해 남겨둠

    # 7. 불용어 제거
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    text = ' '.join(words)

    # 8. 스테밍 (Porter Stemmer)
    ps = PorterStemmer()
    words = text.split()
    words = [ps.stem(word) for word in words]
    text = ' '.join(words)
    
    # 9. 여러 공백을 단일 공백으로 축소
    text = re.sub(r'\s+', ' ', text).strip()

    return text

# 1. 데이터 불러오기
try:
    # ANSI 인코딩으로 파일 읽기 시도
    df = pd.read_csv('data/spam.csv', encoding='ansi')
except UnicodeDecodeError:
    # 실패 시 latin1 인코딩으로 재시도
    df = pd.read_csv('data/spam.csv', encoding='latin1')

cleaned_csv_path = 'data/spam_cleaned.csv'

print("원본 데이터 불러오기 성공.")
print(f"초기 데이터 개수: {len(df)}")

# 2. 데이터 전처리
# 불필요한 열 제거 (Unnamed: 2, 3, 4 열이 존재할 경우)
cols_to_drop = [col for col in ['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'] if col in df.columns]
if cols_to_drop:
    df.drop(columns=cols_to_drop, inplace=True)
    print(f"불필요한 열 제거: {cols_to_drop}")

# 열 이름 변경
df.rename(columns={'v1': 'Category', 'v2': 'Message'}, inplace=True)

# 결측치 확인 및 제거
df.dropna(subset=['Category', 'Message'], inplace=True)
print(f"결측치 제거 후 데이터 개수: {len(df)}")

# 중복 데이터 제거
df.drop_duplicates(subset=['Message'], inplace=True)
print(f"중복 메시지 제거 후 데이터 개수: {len(df)}")

# 텍스트 정규화 함수 적용
print("메시지 텍스트 정규화 (소문자, URL/숫자/이메일/전화번호 대체, 구두점 제거, 불용어 제거, 스테밍) 시작...")
df['Message'] = df['Message'].apply(clean_text)
print("메시지 텍스트 정규화 완료.")

# 3. 정제된 데이터 저장
df.to_csv(cleaned_csv_path, index=False, encoding='utf-8-sig')

print(f"\n전처리 완료! 정제된 데이터가 다음 경로에 저장되었습니다: \n{cleaned_csv_path}")