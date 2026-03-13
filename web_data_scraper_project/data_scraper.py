import os
import re
import pandas as pd
import requests
from bs4 import BeautifulSoup

print("🔧 Starting data extraction and analysis...")

# Step 1: Load Input.xlsx
input_df = pd.read_excel('Input.xlsx')
print(f"✅ Loaded {len(input_df)} URLs from Input.xlsx")

# Step 2: Load Stop Words and Master Dictionaries
with open('StopWords/StopWords_Generic.txt', 'r', encoding='latin-1') as f:
    stop_words = [line.strip() for line in f.readlines()]

with open('MasterDictionary/positive-words.txt', 'r', encoding='latin-1') as f:
    positive_words = [line.strip() for line in f.readlines()]

with open('MasterDictionary/negative-words.txt', 'r', encoding='latin-1') as f:
    negative_words = [line.strip() for line in f.readlines()]

# Ensure articles folder exists
if not os.path.exists('articles'):
    os.makedirs('articles')

output_data = []

# Step 3: Loop through URLs
for index, row in input_df.iterrows():
    url_id = row['URL_ID']
    url = row['URL']

    print(f"➡️ Processing URL_ID: {url_id}")

    try:
        # Extract article text
        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.content, 'html.parser')

        title = soup.title.string if soup.title else ''
        paragraphs = soup.find_all('p')
        article_text = title + '\n' + '\n'.join([p.get_text() for p in paragraphs])

        # Save article to file
        with open(f'articles/{url_id}.txt', 'w', encoding='utf-8') as file:
            file.write(article_text)

        print(f"✅ Saved article: articles/{url_id}.txt")

        # Clean and Tokenize
        words = [word for word in re.findall(r'\w+', article_text.lower()) if word not in stop_words]
        word_count = len(words)

        # Analysis
        positive_score = sum(1 for word in words if word in positive_words)
        negative_score = sum(1 for word in words if word in negative_words)

        polarity_score = (positive_score - negative_score) / (positive_score + negative_score + 0.000001)
        subjectivity_score = (positive_score + negative_score) / (word_count + 0.000001)

        sentences = re.split(r'[.!?]', article_text)
        avg_sentence_length = word_count / len(sentences) if len(sentences) else 0

        complex_words = [word for word in words if len(re.findall(r'[aeiouAEIOU]', word)) > 2]
        complex_word_count = len(complex_words)

        percentage_complex_words = (complex_word_count / word_count * 100) if word_count else 0
        fog_index = 0.4 * (avg_sentence_length + percentage_complex_words)

        total_syllables = sum(len(re.findall(r'[aeiouAEIOU]', word)) for word in words)
        syllable_per_word = total_syllables / word_count if word_count else 0

        personal_pronouns = len(re.findall(r'\b(I|we|my|ours|us)\b', article_text, re.I))

        avg_word_length = sum(len(word) for word in words) / word_count if word_count else 0

        output_data.append({
            'URL_ID': url_id,
            'URL': url,
            'POSITIVE SCORE': positive_score,
            'NEGATIVE SCORE': negative_score,
            'POLARITY SCORE': polarity_score,
            'SUBJECTIVITY SCORE': subjectivity_score,
            'AVG SENTENCE LENGTH': round(avg_sentence_length, 2),
            'PERCENTAGE OF COMPLEX WORDS': round(percentage_complex_words, 2),
            'FOG INDEX': round(fog_index, 2),
            'AVG NUMBER OF WORDS PER SENTENCE': round(avg_sentence_length, 2),
            'COMPLEX WORD COUNT': complex_word_count,
            'WORD COUNT': word_count,
            'SYLLABLE PER WORD': round(syllable_per_word, 2),
            'PERSONAL PRONOUNS': personal_pronouns,
            'AVG WORD LENGTH': round(avg_word_length, 2)
        })

        print(f"📊 Analysis completed for URL_ID: {url_id}")

    except Exception as e:
        print(f"❌ Error processing {url_id}: {e}")

# Step 4: Save Output.xlsx
output_df = pd.DataFrame(output_data)
output_df.to_excel('output.xlsx', index=False)

print("🎉 Data extraction and analysis completed successfully!")
