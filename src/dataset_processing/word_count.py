import os
import json
import re
from collections import Counter
from pathlib import Path

# Malayalam Unicode range: U+0D00 – U+0D7F
_MALAYALAM_PATTERN = re.compile(r'^[\u0D00-\u0D7F]+$')

def is_malayalam_only(text: str) -> bool:
    """Check if every character in text falls within the Malayalam Unicode range."""
    return bool(_MALAYALAM_PATTERN.match(text))

def process_file(file_path):
    words_list = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            segments = data.get('segments', [])
            for segment in segments:
                words = segment.get('words', [])
                for word_info in words:
                    word_str = word_info.get('word', '').strip()
                    if word_str and is_malayalam_only(word_str):
                        words_list.append(word_str)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
    return words_list

def main():
    transcript_dir = Path("/home/adarsh/PROJECTS/LipReading/Raw Dataset/whisper_transcript")
    output_dir = Path("/home/adarsh/PROJECTS/LipReading/src/dataset_processing")
    output_file = output_dir / "word_counts.txt"
    top_50_file = output_dir / "top_50_words.txt"
    
    all_words = []
    
    print(f"Reading json files from {transcript_dir}...")
    json_files = list(transcript_dir.glob('*.json'))
    
    if not json_files:
        print("No .json files found.")
        return
        
    for file_path in json_files:
        words = process_file(file_path)
        all_words.extend(words)
        
    counter = Counter(all_words)
    
    print(f"Found {len(json_files)} files.")
    print(f"Total valid Malayalam words: {len(all_words)}")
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

    # Export purely the top 50 words to be read by the pipeline
    with open(top_50_file, 'w', encoding='utf-8') as f:
        for word, _ in counter.most_common(50):
            f.write(f"{word}\n")

    print(f"Top 50 words file saved to: {top_50_file}")

if __name__ == '__main__':
    main()
