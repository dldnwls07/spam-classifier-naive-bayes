import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import json
import os

# 현재 스크립트 파일의 디렉토리 경로
current_directory = os.path.dirname(os.path.abspath(__file__))

# 파일 경로 설정
cleaned_csv_path = os.path.join(current_directory, 'data', 'spam_cleaned.csv')
results_json_path = os.path.join(current_directory, 'results.json')

# 1. 데이터 불러오기
try:
    df = pd.read_csv(cleaned_csv_path, encoding='utf-8-sig')
except FileNotFoundError:
    print(f"오류: {cleaned_csv_path} 파일을 찾을 수 없습니다. preprocess.py를 먼저 실행해주세요.")
    exit()

print("데이터 불러오기 성공.")

# 데이터 정리 (NaN 값 제거 및 문자열 변환)
df = df.dropna(subset=['Message', 'Category'])
df['Message'] = df['Message'].astype(str)

# 2. 클래스 분포 시각화 (Ham vs Spam)
plt.figure(figsize=(6, 4))
sns.countplot(x='Category', data=df)
plt.title('Distribution of Ham vs Spam Messages')
plt.xlabel('Category')
plt.ylabel('Number of Messages')
plt.savefig(os.path.join(current_directory, 'ham_spam_distribution.png'))
plt.close()
print("'ham_spam_distribution.png' 저장 완료.")

# 3. 단어 구름 (Word Cloud) 생성
# Ham 메시지 단어 구름
ham_messages = ' '.join(df[df['Category'] == 'ham']['Message'].astype(str))
wordcloud_ham = WordCloud(width=800, height=400, background_color='white').generate(ham_messages)
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud_ham, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud for Ham Messages')
plt.savefig(os.path.join(current_directory, 'wordcloud_ham.png'))
plt.close()
print("'wordcloud_ham.png' 저장 완료.")

# Spam 메시지 단어 구름
spam_messages = ' '.join(df[df['Category'] == 'spam']['Message'].astype(str))
wordcloud_spam = WordCloud(width=800, height=400, background_color='white').generate(spam_messages)
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud_spam, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud for Spam Messages')
plt.savefig(os.path.join(current_directory, 'wordcloud_spam.png'))
plt.close()
print("'wordcloud_spam.png' 저장 완료.")

# 4. 모델 성능 비교 시각화 (초기에는 빈 그래프, nb.py 실행 후 업데이트)
# results.json 파일이 존재하면 읽어서 그래프 생성
if os.path.exists(results_json_path):
    with open(results_json_path, 'r', encoding='utf-8') as f:
        results = json.load(f)

    models = list(results.keys())
    accuracies = [results[model]['accuracy'] for model in models]
    f1_scores = [results[model]['f1_score'] for model in models]

    x = range(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar([i - width/2 for i in x], accuracies, width, label='Accuracy')
    rects2 = ax.bar([i + width/2 for i in x], f1_scores, width, label='F1 Score')

    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0.8, 1.0) # 성능 지표 범위 조정

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2)

    fig.tight_layout()
    plt.savefig(os.path.join(current_directory, 'model_performance_comparison.png'))
    plt.close()
    print("'model_performance_comparison.png' 저장 완료.")
else:
    print(f"'results.json' 파일을 찾을 수 없습니다. 모델 성능 비교 그래프는 nb.py 실행 후 생성됩니다.")

print("\n시각화 스크립트 실행 완료.")
