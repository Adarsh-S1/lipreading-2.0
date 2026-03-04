"""
Word Character Table Generator
================================
Reads all JSON3 transcript files from the Raw Dataset/transcripts directory,
extracts unique words, and creates a formatted table showing:
  <word>  <characters separated by spaces>  <character count>

Output is sorted in descending order by character count.
No duplicate words are included.
"""

import os
import json
import string
from pathlib import Path


# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent  # project root
TRANSCRIPT_DIR = BASE_DIR / "Raw Dataset" / "transcripts"
OUTPUT_FILE = BASE_DIR / "src" / "dataset_evaluation" / "word_character_table.txt"


def extract_text_from_json3(file_path: Path) -> str:
    """Read a JSON3 file and concatenate all utf8 segments."""
    text = ""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            for event in data.get("events", []):
                for seg in event.get("segs", []):
                    utf8 = seg.get("utf8", "")
                    if utf8:
                        text += utf8
    except Exception as e:
        print(f"  ⚠ Error reading {file_path.name}: {e}")
    return text


def extract_words(text: str) -> list[str]:
    """Clean text and split into individual words."""
    # Remove known punctuation (safe for Malayalam — no regex \w splitting)
    punctuations = string.punctuation + "।॥\u201c\u201d\u2018\u2019,."
    translator = str.maketrans("", "", punctuations)
    text = text.translate(translator)
    # Split on whitespace, strip zero-width joiners
    words = text.replace("\u200d", "").split()
    return [w.strip() for w in words if w.strip()]


def characters_separated(word: str) -> str:
    """Return the characters of a word separated by spaces."""
    return " ".join(list(word))


def main():
    print(f"📂 Reading JSON3 files from:\n   {TRANSCRIPT_DIR}\n")

    json3_files = sorted(TRANSCRIPT_DIR.glob("*.json3"))
    if not json3_files:
        print("❌ No .json3 files found!")
        return

    # Collect all unique words across every file
    unique_words: set[str] = set()
    for fp in json3_files:
        text = extract_text_from_json3(fp)
        words = extract_words(text)
        unique_words.update(words)

    print(f"📄 Files processed : {len(json3_files)}")
    print(f"🔤 Unique words    : {len(unique_words)}\n")

    # Build list of (word, char_separated, char_count) sorted by char_count descending
    word_entries = []
    for word in unique_words:
        char_sep = characters_separated(word)
        char_count = len(list(word))  # number of Unicode codepoints
        word_entries.append((word, char_sep, char_count))

    # Sort descending by character count; tie-break alphabetically
    word_entries.sort(key=lambda e: (-e[2], e[0]))

    # ── Compute column widths for a neat table ──────────────────────────────
    max_word_len = max(len(e[0]) for e in word_entries) if word_entries else 10
    max_sep_len = max(len(e[1]) for e in word_entries) if word_entries else 10
    count_width = 6  # character counts are small numbers

    col_w = max(max_word_len, len("Word"))
    col_s = max(max_sep_len, len("Characters"))
    col_c = max(count_width, len("Count"))

    # ── Write the output file ───────────────────────────────────────────────
    os.makedirs(OUTPUT_FILE.parent, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        border = "=" * (col_w + col_s + col_c + 10)

        f.write(f"{border}\n")
        f.write(f"{'WORD CHARACTER TABLE':^{len(border)}}\n")
        f.write(f"{border}\n")
        f.write(
            f" {'Word':<{col_w}}  │  {'Characters':<{col_s}}  │  {'Count':>{col_c}}\n"
        )
        f.write(f"{'-' * len(border)}\n")

        for word, char_sep, char_count in word_entries:
            f.write(
                f" {word:<{col_w}}  │  {char_sep:<{col_s}}  │  {char_count:>{col_c}}\n"
            )

        f.write(f"{border}\n")
        f.write(f" Total unique words: {len(word_entries)}\n")

    print(f"✅ Table saved to:\n   {OUTPUT_FILE}")
    print(f"   ({len(word_entries)} unique words written)")


if __name__ == "__main__":
    main()
