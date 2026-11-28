# ==============================================================================
# STEP 1: DATASET EXPLORATION (Understanding the raw data)
# ==============================================================================

import os

import pandas as pd

# ------------------------------------------------------------------------------
# 1. SETUP FOLDER PATHS
# ------------------------------------------------------------------------------


DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'cornell_movie_dialogs_corpus', 
    'cornell movie-dialogs corpus'
)


LINES_PATH = os.path.join(DATA_DIR, 'movie_lines.txt')


CONVS_PATH = os.path.join(DATA_DIR, 'movie_conversations.txt')


# ------------------------------------------------------------------------------
# 2. LOAD 'movie_lines.txt' (All spoken lines)

lines = pd.read_csv(
    LINES_PATH,                    # The path to the text file we want to read
    sep=r' \+\+\+\$\+\+\+ ',       # The separator between columns (using \ before + and $ because they are special regex symbols)
    header=None,                   # Tell pandas: "The file has NO column titles in row 1"
    names=[                        # Manually give names to each of the 5 columns:
        'lineID',                  # 1. Unique ID for this line (e.g., L1045)
        'characterID',             # 2. ID of character who spoke (e.g., u0)
        'movieID',                 # 3. ID of movie this came from (e.g., m0)
        'characterName',           # 4. Name of character (e.g., BIANCA)
        'text'                     # 5. The actual dialogue sentence (e.g., "They do not!")
    ],
    engine='python',               # Use Python's parser engine (needed for multi-character separators)
    encoding='latin-1',            # Use 'latin-1' encoding to avoid crashing on special/foreign characters
    on_bad_lines='skip',           # If a broken line exists, ignore it and keep going
    quoting=3                      # 3 means csv.QUOTE_NONE: treat quote marks ("") as normal text, not special CSV boundaries
)

print("=== movie_lines.txt ===")


print("Shape (rows, columns):", lines.shape)

print("Columns:", list(lines.columns))


print("\nMissing values per column:")
print(lines.isna().sum())


print("\nFirst 3 rows:")
print(lines.head(3).to_string())


# ------------------------------------------------------------------------------
# 3. LOAD 'movie_conversations.txt' (Which line replies to which)
# ------------------------------------------------------------------------------

convs = pd.read_csv(
    CONVS_PATH,                    # The path to the conversations file
    sep=r' \+\+\+\$\+\+\+ ',       # Same separator: " +++$+++ "
    header=None,                   # No header row in the file
    names=[                        # Name the 4 columns:
        'speaker1',                # 1. ID of first speaker
        'speaker2',                # 2. ID of second speaker
        'movieID',                 # 3. ID of movie
        'lineIDList'               # 4. Text showing order of lines: "['L194', 'L195', ...]"
    ],
    engine='python',               # Use Python parser engine
    encoding='utf-8',              # Standard UTF-8 encoding works fine here
    quoting=3                      # Treat quote characters as plain text
)


print("\n=== movie_conversations.txt ===")

# Print shape: (83097, 4) -> 83,097 total conversations
print("Shape (rows, columns):", convs.shape)

# Check if any values are missing in the conversations table (0 missing!)
print("Missing values per column:")
print(convs.isna().sum())

# Show the first 3 conversation rows
print("\nFirst 3 rows:")
print(convs.head(3).to_string())

print('bbbbbbbbbbbbbaaaaaaaaaaaalllllllllllllll')
# ------------------------------------------------------------------------------
# 4. ANALYZE CONVERSATION LENGTHS
# ------------------------------------------------------------------------------
# 'lineIDList' currently holds strings like: "['L194', 'L195']".
# lambda s: len(eval(s)) does two things for every row:
#   1. eval(s) converts the string into a real Python list: ['L194', 'L195']
#   2. len(...) counts how many line IDs are in that list (e.g., 2)
# We store this count in a new column called 'numLines':
convs['numLines'] = convs['lineIDList'].apply(lambda s: len(eval(s)))

# Check the smallest, average, and largest number of lines per conversation:
# .min() is the shortest conversation (2 lines)
# .mean() is the average length (~3.67 lines)
# .max() is the longest conversation (89 lines)
print("\nLines per conversation (min / average / max):",
      convs['numLines'].min(), 
      round(convs['numLines'].mean(), 2), 
      convs['numLines'].max())

# Count how many conversations have fewer than 2 lines:
# (Since a conversation needs at least 2 lines: 1 question + 1 answer)
# The result is 0, which means every single conversation is valid!
print("Conversations with only 1 line:", (convs['numLines'] < 2).sum())
