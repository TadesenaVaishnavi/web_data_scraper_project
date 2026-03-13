import os
import pandas as pd
import nltk
from textblob import TextBlob
import pyphen
import matplotlib.pyplot as plt



# Download punkt tokenizer if not already
nltk.download('punkt', quiet=True)

# Initialize syllable dictionary
dic = pyphen.Pyphen(lang='en')

# Count syllables in a word
def count_syllables(word):
    return max(1, len(dic.inserted(word).split('-')))

# Check if word is complex (3+ syllables)
def is_complex(word):
    return count_syllables(word) >= 3

# Count personal pronouns
def count_personal_pronouns(text):
    pronouns = ['I', 'me', 'my', 'we', 'us', 'our']
    words = text.lower().split()
    return sum(words.count(p.lower()) for p in pronouns)

# Folder containing saved articles
folder = 'articles/'
output_rows = []

# Read all URL_IDs from Input.xlsx
df_input = pd.read_excel('Input.xlsx')  # Make sure 'URL_ID' is the column name
all_urls = df_input['URL_ID'].tolist()

for url_id in all_urls:
    file_path = os.path.join(folder, f"{url_id}.txt")
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read().strip()

        if not text:
            output_rows.append([url_id] + [float('nan')] * 13)
            continue

        # Sentences and words
        sentences = nltk.sent_tokenize(text)
        words = [w for w in nltk.word_tokenize(text) if w.isalpha()]

        word_count = len(words)
        sentence_count = len(sentences) if sentences else 1

        complex_words = sum(is_complex(w) for w in words)
        perc_complex = (complex_words / word_count) * 100 if word_count else 0
        avg_sentence_len = word_count / sentence_count
        fog_index = 0.4 * (avg_sentence_len + perc_complex)
        syllables_per_word = sum(count_syllables(w) for w in words) / word_count if word_count else 0
        avg_word_len = sum(len(w) for w in words) / word_count if word_count else 0
        personal_pronouns = count_personal_pronouns(text)

        # Sentiment
        blob = TextBlob(text)
        subjectivity = blob.sentiment.subjectivity
        positive_score = sum([sentence.sentiment.polarity for sentence in blob.sentences if sentence.sentiment.polarity > 0])
        negative_score = sum([-sentence.sentiment.polarity for sentence in blob.sentences if sentence.sentiment.polarity < 0])
        polarity_score = (positive_score - negative_score) / (positive_score + negative_score + 1e-6)

        output_rows.append([
            url_id, positive_score, negative_score, polarity_score, subjectivity,
            avg_sentence_len, perc_complex, fog_index, avg_sentence_len, complex_words,
            word_count, syllables_per_word, personal_pronouns, avg_word_len
        ])
    else:
        # Article missing → append NaN
        output_rows.append([url_id] + [float('nan')] * 13)

# Define columns
columns = [
    'URL_ID', 'POSITIVE SCORE', 'NEGATIVE SCORE', 'POLARITY SCORE', 'SUBJECTIVITY SCORE',
    'AVG SENTENCE LENGTH', 'PERCENTAGE OF COMPLEX WORDS', 'FOG INDEX', 'AVG WORDS PER SENTENCE',
    'COMPLEX WORD COUNT', 'WORD COUNT', 'SYLLABLE PER WORD', 'PERSONAL PRONOUNS', 'AVG WORD LENGTH'
]

# Create DataFrame and save CSV
df = pd.DataFrame(output_rows, columns=columns)
df.to_csv('final_output.csv', index=False)

# -------------------------------
# Summary & Missing Articles
# -------------------------------
print("\n📌 Missing or failed articles:")
missing_articles = df[df.isna().any(axis=1)]
print(missing_articles[['URL_ID']])

print("\n📊 Summary statistics of the CSV:\n")
print(df.describe())
print("✅ CSV saved as final_output.csv")

# -------------------------------
# Basic & Advanced Visualization
# -------------------------------

# Histogram of Polarity Scores
plt.figure(figsize=(8,5))
plt.hist(df['POLARITY SCORE'].dropna(), bins=20, color='skyblue', edgecolor='black')
plt.title('Distribution of Polarity Scores')
plt.xlabel('Polarity Score')
plt.ylabel('Frequency')
plt.show()

import matplotlib
matplotlib.use('Agg')

# ✅ Save this plot automatically
plt.savefig('polarity_histogram.png', dpi=300, bbox_inches='tight')

# Histogram of Fog Index
plt.figure(figsize=(8,5))
plt.hist(df['FOG INDEX'].dropna(), bins=20, color='lightgreen', edgecolor='black')
plt.title('Distribution of Fog Index')
plt.xlabel('Fog Index')
plt.ylabel('Frequency')
plt.show()

import matplotlib
matplotlib.use('Agg')

# ✅ Save this plot automatically
plt.savefig('fog_index_histogram.png', dpi=300, bbox_inches='tight')

# Scatter plot: Positive vs Negative Scores
plt.figure(figsize=(8,5))
plt.scatter(df['POSITIVE SCORE'], df['NEGATIVE SCORE'], color='orange')
plt.title('Positive vs Negative Scores')
plt.xlabel('Positive Score')
plt.ylabel('Negative Score')
plt.show()
import matplotlib
matplotlib.use('Agg')

# ✅ Save this plot automatically
plt.savefig('Postive_Negative_ScatterPlot.png', dpi=300, bbox_inches='tight')

# Top 10 most complex articles by FOG INDEX
top_complex = df.sort_values(by='FOG INDEX', ascending=False).head(10)
print("\nTop 10 most complex articles:\n", top_complex[['URL_ID', 'FOG INDEX']])

# Top 10 articles with extreme polarity
top_positive = df.sort_values(by='POLARITY SCORE', ascending=False).head(10)
top_negative = df.sort_values(by='POLARITY SCORE').head(10)
print("\nTop 10 most positive articles:\n", top_positive[['URL_ID', 'POLARITY SCORE']])
print("\nTop 10 most negative articles:\n", top_negative[['URL_ID', 'POLARITY SCORE']])

# -------------------------------
# Export Summary CSV
# -------------------------------
summary = df[['URL_ID', 'POLARITY SCORE', 'SUBJECTIVITY SCORE', 'FOG INDEX', 'PERCENTAGE OF COMPLEX WORDS']]
summary.to_csv('summary_output.csv', index=False)
print("✅ Summary CSV saved as summary_output.csv")

# -------------------------------
# Identify Key Insights
# -------------------------------

# Top 5 subjective articles
top_subjective = df.nlargest(5, 'SUBJECTIVITY SCORE')[['URL_ID', 'SUBJECTIVITY SCORE']]
print("Top 5 subjective articles:\n", top_subjective)

# Top 5 articles with most personal pronouns
top_pronouns = df.nlargest(5, 'PERSONAL PRONOUNS')[['URL_ID', 'PERSONAL PRONOUNS']]
print("\nTop 5 articles by personal pronouns:\n", top_pronouns)

# -------------------------------
# Correlation Analysis
# -------------------------------
correlation = df[['POLARITY SCORE', 'FOG INDEX', 'AVG SENTENCE LENGTH', 'PERCENTAGE OF COMPLEX WORDS']].corr()
print("\nCorrelation matrix:\n", correlation)


# Combined Scatter Plot
plt.figure(figsize=(10,6))
scatter = plt.scatter(
    df['POLARITY SCORE'], 
    df['FOG INDEX'], 
    s=df['PERCENTAGE OF COMPLEX WORDS']*2,  # size proportional to complexity
    c=df['SUBJECTIVITY SCORE'],  # color = subjectivity
    cmap='coolwarm',
    alpha=0.7
)
plt.colorbar(scatter, label='Subjectivity Score')
plt.xlabel('Polarity Score')
plt.ylabel('Fog Index')
plt.title('Polarity vs Fog Index (size = % Complex Words, color = Subjectivity)')
plt.grid(True)
plt.show()

# Highlight Top Articles
top_articles = pd.concat([
    df.nlargest(5, 'POLARITY SCORE'),
    df.nsmallest(5, 'POLARITY SCORE')
])

for i, row in top_articles.iterrows():
    plt.text(row['POLARITY SCORE'], row['FOG INDEX'], row['URL_ID'], fontsize=8)

# Optional Extensions
plt.savefig('dashboard.png', dpi=300, bbox_inches='tight')
