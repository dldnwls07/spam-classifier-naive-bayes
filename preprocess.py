"""원본 spam.csv를 정제해서 data/spam_cleaned.csv로 저장합니다."""
from pathlib import Path

import pandas as pd

from text_utils import clean_text

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / 'data' / 'spam.csv'
CLEANED_PATH = BASE_DIR / 'data' / 'spam_cleaned.csv'


def load_raw(path):
    # 예전에는 'ansi' 인코딩을 써서 윈도우에서만 돌아갔음 → utf-8 먼저, 안 되면 latin1
    for encoding in ('utf-8', 'latin1'):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f'{path} 인코딩을 읽을 수 없습니다.')


def main():
    df = load_raw(RAW_PATH)
    print(f'원본 데이터: {len(df)}건')

    # Kaggle 버전(v1, v2 + 빈 열)과 정리된 버전(Category, Message) 둘 다 받기
    df = df.rename(columns={'v1': 'Category', 'v2': 'Message'})[['Category', 'Message']]
    df = df.dropna().drop_duplicates(subset='Message')
    print(f'결측치·중복 제거 후: {len(df)}건')

    df['Message'] = df['Message'].map(clean_text)
    # 정제 후 빈 문장이 된 행은 학습에 쓸 수 없으므로 제외
    df = df[df['Message'].str.len() > 0]
    print(f'빈 문장 제거 후: {len(df)}건')

    df.to_csv(CLEANED_PATH, index=False, encoding='utf-8-sig')
    print(f'저장 완료: {CLEANED_PATH.relative_to(BASE_DIR)}')


if __name__ == '__main__':
    main()
