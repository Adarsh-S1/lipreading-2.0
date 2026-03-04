import os
import json
import re
from collections import Counter
from pathlib import Path

def process_file(file_path):
    text = ""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            events = data.get('events', [])
            for event in events:
                segs = event.get('segs', [])
                for seg in segs:
                    if 'utf8' in seg:
                        text += seg['utf8']
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
    return text

import string

def extract_words(text):
    # Standard regex \w doesn't include Malayalam vowel signs and combining characters,
    # so [^\w\s] will break Malayalam words into isolated consonants.
    # We instead safely remove known English punctuations and just split by whitespace.
    punctuations = string.punctuation + '।॥”"“’‘,.'
    translator = str.maketrans('', '', punctuations)
    text = text.translate(translator)
    
    # Split by whitespace
    words = text.split()
    return [w for w in words if w.strip()]

def main():
    transcript_dir = Path("/home/adarsh/PROJECTS/LipReading/Raw Dataset/transcripts")
    output_file = Path("/home/adarsh/PROJECTS/LipReading/src/dataset_processing/word_counts.txt")
    
    all_words = []
    
    print(f"Reading json3 files from {transcript_dir}...")
    json3_files = list(transcript_dir.glob('*.json3'))
    
    if not json3_files:
        print("No .json3 files found.")
        return
        
    for file_path in json3_files:
        text = process_file(file_path)
        words = extract_words(text)
        all_words.extend(words)
        
    counter = Counter(all_words)
    
    print(f"Found {len(json3_files)} files.")
    print(f"Total words: {len(all_words)}")
    print(f"Unique words: {len(counter)}")
    
    # Save the ranked word counts to a visually appealing formatted text file
    with open(output_file, 'w', encoding='utf-8') as f:
        title = " WORD FREQUENCY COUNT "
        f.write(f"{'='*60}\n")
        f.write(f"{title:^60}\n")
        f.write(f"{'='*60}\n")
        f.write(f"{'Rank':<8} | {'Word':<35} | {'Count':>10}\n")
        f.write(f"{'-'*60}\n")
        
        for rank, (word, count) in enumerate(counter.most_common(), 1):
            f.write(f"{rank:<8} | {word:<35} | {count:>10,}\n")
            
        f.write(f"{'='*60}\n")
        
    print(f"Visually appealing word count file saved to: {output_file}")

if __name__ == '__main__':
    main()
