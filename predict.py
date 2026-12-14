"""저장된 모델로 영어 문장이 스팸인지 분류합니다.

사용법:
    python predict.py                          # 대화형으로 여러 문장 입력
    python predict.py "WINNER! Claim your prize now"   # 한 문장만 바로 분류
"""
import sys
from pathlib import Path

import joblib

from text_utils import clean_text

MODEL_PATH = Path(__file__).resolve().parent / 'spam_model.joblib'


def load_model():
    if not MODEL_PATH.exists():
        sys.exit('모델 파일이 없습니다. 먼저 python nb.py 로 학습해 주세요.')
    return joblib.load(MODEL_PATH)


def predict_spam(model, message):
    """(라벨, 스팸일 확률)을 돌려줍니다."""
    spam_prob = model.predict_proba([clean_text(message)])[0][1]
    label = 'Spam (스팸 메시지)' if spam_prob >= 0.5 else 'Ham (정상 메시지)'
    return label, spam_prob


def main():
    model = load_model()

    if len(sys.argv) > 1:
        label, prob = predict_spam(model, ' '.join(sys.argv[1:]))
        print(f'{label}  (스팸 확률 {prob:.1%})')
        return

    print('--- 영어 스팸 메시지 분류기 ---')
    print("분류할 영어 문장을 입력하세요. (끝내려면 'exit')")
    while True:
        try:
            text = input('\n메시지 입력: ').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() == 'exit':
            break
        if not text:
            continue
        label, prob = predict_spam(model, text)
        print(f'분류 결과: {label}  (스팸 확률 {prob:.1%})')
    print('분류기를 종료합니다.')


if __name__ == '__main__':
    main()
