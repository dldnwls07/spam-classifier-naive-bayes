"""전처리 공통 모듈.

preprocess.py(학습 데이터 정제)와 predict.py(새 문장 분류)가 같은 함수를 쓰도록
한 곳에 모아 두었습니다. 학습 때와 예측 때 전처리가 어긋나면 성능이 떨어지기 때문입니다.
"""
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# 정규식은 한 번만 컴파일해 두고 재사용
_URL_RE = re.compile(r'http\S+|www\S+|https\S+')
_EMAIL_RE = re.compile(r'\S*@\S*\s?')
_PHONE_RE = re.compile(r'\b(?:\+?(\d{1,3}))?[-. (]*(\d{3})[-. )]*(\d{3})[-. ]*(\d{4})\b')
_LONG_DIGITS_RE = re.compile(r'\b\d{10,12}\b')
_NUMBER_RE = re.compile(r'\d+')
_NON_ALPHA_RE = re.compile(r'[^a-z_ ]')


def _load_stopwords():
    try:
        return frozenset(stopwords.words('english'))
    except LookupError:
        nltk.download('stopwords', quiet=True)
        return frozenset(stopwords.words('english'))


# 불용어 집합과 스테머는 모듈을 불러올 때 한 번만 만든다
# (예전 코드는 문장마다 새로 만들어서 5천 건 처리에 시간이 오래 걸렸음)
STOP_WORDS = _load_stopwords()
_STEMMER = PorterStemmer()


def clean_text(text):
    """소문자화 → URL·이메일·전화번호·숫자를 토큰으로 치환 → 특수문자·불용어 제거 → 스테밍."""
    text = str(text).lower()
    text = _URL_RE.sub(' _url_ ', text)
    text = _EMAIL_RE.sub(' _email_ ', text)
    text = _PHONE_RE.sub(' _phone_ ', text)
    text = _LONG_DIGITS_RE.sub(' _phone_ ', text)
    text = _NUMBER_RE.sub(' _number_ ', text)
    text = _NON_ALPHA_RE.sub(' ', text)
    words = (w for w in text.split() if w not in STOP_WORDS)
    return ' '.join(_STEMMER.stem(w) for w in words)
