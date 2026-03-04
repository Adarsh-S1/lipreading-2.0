import json, string
from pathlib import Path

TRANSCRIPT_DIR = Path('/home/adarsh/PROJECTS/LipReading/Raw Dataset/transcripts')

all_text = ''
for fp in sorted(TRANSCRIPT_DIR.glob('*.json3')):
    with open(fp, 'r', encoding='utf-8') as f:
        data = json.load(f)
        for event in data.get('events', []):
            for seg in event.get('segs', []):
                utf8 = seg.get('utf8', '')
                if utf8:
                    all_text += utf8

# Clean like the word extraction does
punctuations = string.punctuation + '।॥\u201c\u201d\u2018\u2019,.'
print('Removing these punctuations: ',punctuations)
all_text = all_text.translate(str.maketrans('', '', punctuations))
all_text = all_text.replace('\u200d', '')
print("removing : \u200d")

# Get all unique characters (excluding whitespace/newlines)
unique_chars = set()
for ch in all_text:
    if not ch.isspace():
        unique_chars.add(ch)

print(f'Total unique characters: {len(unique_chars)}')
print()

# Sort and display them
sorted_chars = sorted(unique_chars)
print('All unique characters:')
print(' '.join(sorted_chars))