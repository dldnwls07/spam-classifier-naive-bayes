"""데이터 분포, 단어 구름, 모델 성능 비교 그래프를 PNG로 저장합니다."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'data' / 'spam_cleaned.csv'
RESULTS_PATH = BASE_DIR / 'results.json'


def save(fig, name):
    fig.tight_layout()
    fig.savefig(BASE_DIR / name)
    plt.close(fig)
    print(f'{name} 저장 완료')


def plot_distribution(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x='Category', data=df, ax=ax)
    ax.set(title='Distribution of Ham vs Spam Messages', xlabel='Category', ylabel='Number of Messages')
    save(fig, 'ham_spam_distribution.png')


def plot_wordclouds(df):
    for category in ('ham', 'spam'):
        text = ' '.join(df.loc[df['Category'] == category, 'Message'])
        cloud = WordCloud(width=800, height=400, background_color='white').generate(text)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(cloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(f'Word Cloud for {category.capitalize()} Messages')
        save(fig, f'wordcloud_{category}.png')


def plot_results():
    if not RESULTS_PATH.exists():
        print('results.json이 없어서 성능 그래프는 건너뜁니다. (python nb.py 먼저 실행)')
        return
    results = json.loads(RESULTS_PATH.read_text(encoding='utf-8'))
    metrics = [('accuracy', 'Accuracy'), ('f1_score', 'F1 (weighted)'), ('spam_recall', 'Spam recall')]
    models = list(results)
    width = 0.8 / len(metrics)

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (key, label) in enumerate(metrics):
        xs = [m + (i - (len(metrics) - 1) / 2) * width for m in range(len(models))]
        bars = ax.bar(xs, [results[m].get(key, 0) for m in models], width, label=label)
        ax.bar_label(bars, fmt='%.3f', fontsize=8)
    ax.set(title='Model Performance Comparison', ylabel='Score', ylim=(0.6, 1.08))
    ax.set_xticks(range(len(models)), models)
    ax.legend(loc='upper center', ncols=3)
    save(fig, 'model_performance_comparison.png')


def main():
    if not DATA_PATH.exists():
        sys.exit(f'{DATA_PATH.name}이 없습니다. python preprocess.py 를 먼저 실행해 주세요.')
    df = pd.read_csv(DATA_PATH, encoding='utf-8-sig').dropna(subset=['Category', 'Message'])
    df['Message'] = df['Message'].astype(str)

    plot_distribution(df)
    plot_wordclouds(df)
    plot_results()


if __name__ == '__main__':
    main()
