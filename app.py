# ==============================================================================
# STEP 1: DATASET EXPLORATION (Understanding the raw data)
# ==============================================================================
#L = 	Line ID — unique ID for one sentence  Example: L985.
#u = User / Character ID — unique ID for the speaker (u0 = BIANCA)
#m = Movie ID — unique ID for the movie (m0 = 10 Things I Hate About You)

import os
import re   
import numpy as np
import pandas as pd
# pyrefly: ignore[missing-import]
from nltk.stem import PorterStemmer 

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
# 2. LOAD 'movie_lines.txt' (All spoken lines) ( L1045 +++$+++ u0 +++$+++ m0 +++$+++ BIANCA +++$+++ They do not! )

lines = pd.read_csv(
    LINES_PATH,                    
    sep=r' \+\+\+\$\+\+\+ ',       
    header=None,                   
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

print("===first one  movie_lines.txt ===")


print("Shape (rows, columns):", lines.shape)

print("Columns:", list(lines.columns))


print("\nMissing values per column:")
print(lines.isna().sum())


print("\nFirst 3 rows:")
print(lines.head(3).to_string())


# ------------------------------------------------------------------------------
# 3. LOAD 'movie_conversations.txt' (Which line replies to which) (u0 +++$+++ u2 +++$+++ m0 +++$+++ ['L276', 'L277'])
# ------------------------------------------------------------------------------

# eita basically nisi context bhujar joje kon line tar por kon line

convs = pd.read_csv(
    CONVS_PATH,                    
    sep=r' \+\+\+\$\+\+\+ ',       
    header=None,                   
    names=[                        
        'speaker1',               
        'speaker2',                
        'movieID',                 
        'lineIDList'               
    ],
    engine='python',               # Use Python parser engine
    encoding='utf-8',              # Standard UTF-8 encoding works fine here
    quoting=3                      # Treat quote characters as plain text
)


print("\n===  second one movie_conversations.txt ===")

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


# Example: lineIDList "['L4', 'L5']" -> eval -> ['L4', 'L5'] -> len -> 2
# Each row gets its own count, so 3 rows give [3, 2, 1].

convs['numLines'] = convs['lineIDList'].apply(lambda s: len(eval(s)))

print("\nLines per conversation (min / average / max):",
      convs['numLines'].min(), 
      round(convs['numLines'].mean(), 2), 
      convs['numLines'].max())


print("Conversations with only 1 line:", (convs['numLines'] < 2).sum())









# ------------------------------------------------------------------------------
# 5. BUILD (question, reply) PAIRS
# ------------------------------------------------------------------------------

# Step 1: lookup table, line ID -> text.  e.g. 'L1045' -> 'They do not!'

# Step 1: the two columns, side by side

"""lines['lineID']  →  L1045, L1044, L985
lines['text']    →  "They do not!", "They do to!", "I hope so."

# Step 2: zip glues them row by row
zip(...)         →  (L1045, "They do not!"), (L1044, "They do to!"), (L985, "I hope so.")

# Step 3: dict makes the phone book
text_by_id = {
    'L1045': 'They do not!',
    'L1044': 'They do to!',
    'L985':  'I hope so.',
}

# Step 4: look something up
text_by_id['L1044']   →  'They do to!'

"""
text_by_id = dict(zip(lines['lineID'], lines['text']))




pairs = []                                    # empty list, we fill it below
lul=0
for id_text in convs['lineIDList']:           # Step 2: one conversation at a time
    ids = eval(id_text)                       #   "['L194', 'L195']" -> ['L194', 'L195'] # text -> real list
    for a, b in zip(ids, ids[1:]):            # Step 3: pair each line with the next one
        
        text_a = text_by_id.get(a)            #   look up the text (None if missing)
        text_b = text_by_id.get(b)
        # Skip pairs where either text is missing (the NaN values from section 2)
        if isinstance(text_a, str) and isinstance(text_b, str):
            pairs.append((text_a, text_b))

            if lul<2:
                #print('hurrrrrrrrrrrrr')
                #print(pairs)
                lul+=1

print("\n=== pairs ===")
print("Total pairs:", len(pairs))

#for question, reply in pairs[:5]:             # fist q with single ' and ans is with "
    #print(f"{question!r}  ->  {reply!r}")



# 6. CLEAN THE TEXT
# ------------------------------------------------------------------------------


def clean_text(text):
    text = text.lower()                        # 'Can WE' -> 'can we'
    text = re.sub(r'[^a-z0-9 ]', ' ', text)    # anything that isn't a-z, 0-9 or space -> space
    text = re.sub(r'\s+', ' ', text).strip()   # many spaces -> one space, trim the ends
    return text

# Test it on one sentence
#print(clean_text("Can we make this quick?  Roxanne"))
# -> can we make this quick roxanne

# Clean the first pair
first_question, first_reply = pairs[0]
print(clean_text(first_question))
print(clean_text(first_reply))
#print (pairs)




# ------------------------------------------------------------------------------
# 7. TOKENIZE (split a cleaned sentence into a list of words)
# ------------------------------------------------------------------------------
print('77777777777777777777777777777777777777777')
def tokenize(text):
    return text.split()    # 'can we make this' -> ['can', 'we', 'make', 'this']

# Test on one cleaned sentence
print(tokenize("can we make this quick roxanne"))
# -> ['can', 'we', 'make', 'this', 'quick', 'roxanne']

# Tokenize the first cleaned pair
first_question, first_reply = pairs[0]
print(tokenize(clean_text(first_question)))
print(tokenize(clean_text(first_reply)))



print('88888888888888888888888888888888888888888888888888888')
# ------------------------------------------------------------------------------
# 8. STEM (cut each word down to its root)
# ------------------------------------------------------------------------------
  # put this import at the top of the file too

stemmer = PorterStemmer()             # make one stemmer, reuse it for every word

def stem_tokens(tokens):
    # Take a list of words, return a new list with each word stemmed
    return [stemmer.stem(word) for word in tokens]

# Test on a small list
#print(stem_tokens(['running', 'cats', 'happiness']))
# -> ['run', 'cat', 'happi']

# Stem the first tokenized pair
first_question, first_reply = pairs[0]
print(stem_tokens(tokenize(clean_text(first_question))))
print(stem_tokens(tokenize(clean_text(first_reply))))
print('_--------------------------------------------')
#print(pairs)



print('9999999999999999999999999')














# ------------------------------------------------------------------------------
# 9. BUILD THE VOCABULARY (give every word a number)
# ------------------------------------------------------------------------------
from collections import Counter

# Step 1: clean, tokenize and stem EVERY pair, keep the ones that aren't empty
stemmed_pairs = []
for question, reply in pairs:
    q_stems = stem_tokens(tokenize(clean_text(question)))   # e.g. ['can', 'we', 'make', ...]
    r_stems = stem_tokens(tokenize(clean_text(reply)))
    if q_stems and r_stems:                                 # skip if either side ended up empty
        stemmed_pairs.append((q_stems, r_stems))

print("Stemmed pairs:", len(stemmed_pairs))

'''
pairs = [
    ("Hi!", "Hello!"),
    ("Cats are running?", "Yes, fast!"),
] 
Before the loop starts:

python
stemmed_pairs = []

The basket is empty: []

Round 1 ("Hi!", "Hello!"):

Cleaned & stemmed: q_stems = ['hi'], r_stems = ['hello']
stemmed_pairs.append((q_stems, r_stems)) drops it into the basket!
Now stemmed_pairs is:
python
[ (['hi'], ['hello']) ]

Round 2 ("Cats are running?", "Yes, fast!"):

Cleaned & stemmed: q_stems = ['cat', 'are', 'run'], r_stems = ['ye', 'fast']
stemmed_pairs.append((q_stems, r_stems)) drops it into the basket too!
Now stemmed_pairs is:
python
[
    (['hi'], ['hello']),
    (['cat', 'are', 'run'], ['ye', 'fast']),
]





'''

# Step 2: count how often each stem appears (inputs and replies together)
counts = Counter()
for q_stems, r_stems in stemmed_pairs:
    counts.update(q_stems)       # adds every stem in the question
    counts.update(r_stems)       # adds every stem in the reply
#'hi' appears 3 times, 'you' 2 times, 'fine' 1 time, 'go' 1 time



# Step 3: keep the most common words, leaving room for 4 special tokens
MAX_VOCAB = 8000
special = ['<pad>', '<unk>', '<sos>', '<eos>']   # <pad>=filler, <unk>=unknown, <sos>=start, <eos>=end
top_words = [w for w, _ in counts.most_common(MAX_VOCAB - len(special))]

# Step 4: the vocabulary list. Position = the word's number.
id2word = special + top_words                 # number -> word
word2id = {w: i for i, w in enumerate(id2word)}   # word -> number (the reverse)

print("Vocabulary size:", len(id2word))
print("Special numbers:", word2id['<pad>'], word2id['<unk>'], word2id['<sos>'], word2id['<eos>'])

# Step 5: turn the first stemmed pair into numbers
q_stems, r_stems = stemmed_pairs[0]
print("Question words:", q_stems)
print("Question numbers:", [word2id.get(w, word2id['<unk>']) for w in q_stems])








print('10000000000000000000000')




MAX_TOKENS = 55        # longest allowed sentence (we filter longer ones out)
PAD, UNK, SOS, EOS = 0, 1, 2, 3

def to_ids(words):
    # ['hi', 'you'] -> [57, 203]. Unknown words become <unk> (1).
    return [word2id.get(w, UNK) for w in words]








def pad_to(sequences, length):
    # Make every sequence exactly `length` long, filling the end with 0 (<pad>).
    arr = np.zeros((len(sequences), length), dtype='int32')
    for row, seq in enumerate(sequences):
        arr[row, :len(seq)] = seq
    return arr

# Keep only pairs that fit the length limit
filtered = [(q, r) for q, r in stemmed_pairs
            if len(q) <= MAX_TOKENS and len(r) <= MAX_TOKENS]

# The three things the model needs, for every pair:
enc_seqs = [to_ids(q) for q, _ in filtered]                     # encoder reads the question
dec_in   = [[SOS] + to_ids(r) for _, r in filtered]             # decoder is FED this (starts with <sos>)
dec_out  = [to_ids(r) + [EOS] for _, r in filtered]             # decoder must PREDICT this (ends with <eos>)

enc_x = pad_to(enc_seqs, MAX_TOKENS)          # shape (N, 12)
dec_x = pad_to(dec_in,  MAX_TOKENS + 1)       # shape (N, 13)
dec_y = pad_to(dec_out, MAX_TOKENS + 1)       # shape (N, 13)

print("Pairs kept:", len(filtered))
print("encoder input shape:", enc_x.shape)
print("decoder input shape:", dec_x.shape)
print("decoder target shape:", dec_y.shape)

# Show one example as words so you can see the shift
i = 0
print("encoder reads :", [id2word[t] for t in enc_x[i] if t != PAD])
print("decoder fed   :", [id2word[t] for t in dec_x[i] if t != PAD])
print("decoder target:", [id2word[t] for t in dec_y[i] if t != PAD])

















print('11_11_11_11_11_11_11')



# ------------------------------------------------------------------------------
# 11. WORD2VEC (learn a vector of 128 numbers for each word)
# ------------------------------------------------------------------------------
# Needs:  python -m pip install gensim
from gensim.models import Word2Vec

# Word2Vec learns from sentences as lists of stemmed words.
# We use every stemmed question and reply we have.

#Word2Vec is a tool that reads lots of sentences and learns which words have similar meanings (like 'cat' & 'dog', or 'hi' & 'hello').


sentences = []
for q_stems, r_stems in stemmed_pairs:
    sentences.append(q_stems)
    sentences.append(r_stems)

w2v = Word2Vec(
    sentences=sentences,
    vector_size=128,   # each word -> 128 numbers
    window=5,          # look 5 words left and right to learn context
    min_count=2,       # ignore words that appear only once
    workers=4,         # use 4 CPU cores
    epochs=5,          # read the sentences 5 times
)
print('shiiiiiiit')
# Check: words used in similar places should have similar vectors
for probe in ['love', 'go']:
    if probe in w2v.wv:
        print(f"Similar to '{probe}':", [w for w, _ in w2v.wv.most_similar(probe, topn=5)])

# Build the embedding table: row i = the vector for word number i
import numpy as np
rng = np.random.default_rng(42) # bhuji nai etar kaj 

'''# 2. Pick 3 random decimal numbers between 0 and 10:
print(rng.uniform(0, 10, size=3))
# -> [6.97368029 0.94177348 9.75622352]'''

embedding_init = rng.uniform(-0.05, 0.05, size=(len(id2word), 128)).astype('float32')# row 8k and col 128
embedding_init[PAD] = 0.0               # <pad> row stays all zeros

found = 0
'''id2word = [
    '<pad>',   # index 0
    '<unk>',   # index 1
    '<sos>',   # index 2
    '<eos>',   # index 3
    'i',       # index 4  (most common word)
    'you',     # index 5
    'the',     # index 6
    'to',      # index 7
    # ... up to 16,000 words total!
]


w2v = Word2Vec(
    sentences=sentences,
    vector_size=128,   # each word -> 128 numbers
    window=5,          # look 5 words left and right to learn context
    min_count=2,       # ignore words that appear only once
    workers=4,         # use 4 CPU cores
    epochs=5,          # read the sentences 5 times
)

  w2v.wv (Word2Vec's notebook)                 embedding_init (Your chatbot's table)
  ────────────────────────────                 ─────────────────────────────────────
  'love' -> [-0.27,  0.18,  0.10]              0 ('<pad>') : [ 0.00,  0.00,  0.00]
  'i'    -> [-0.04, -0.04,  0.24]              1 ('<unk>') : [-0.04,  0.04,  0.02]
  'dog'  -> [-0.28,  0.13, -0.20]  ──COPY──▶   2 ('i')     : [-0.04, -0.04,  0.24]
  'cat'  -> [-0.27,  0.02,  0.32]              3 ('dog')   : [-0.28,  0.13, -0.20]  ◀── pasted here!
'''
for number, word in enumerate(id2word):
    if number == PAD:
        continue
    if word in w2v.wv:                  # this word has a Word2Vec vector
        embedding_init[number] = w2v.wv[word]
        found += 1

print("Embedding table shape:", embedding_init.shape)
print(f"Words with a Word2Vec vector: {found} of {len(id2word) - 1}")


print('_________12______________')
# ------------------------------------------------------------------------------
# 12. BUILD THE SEQ2SEQ MODEL (encoder + decoder, both LSTM)
# ------------------------------------------------------------------------------
# Needs:  python -m pip install tensorflow
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

V = len(id2word)          # 8000 words
EMB_DIM = 128             # each word gets 128 numbers to describe its meaning
UNITS = 256               # Size of the LSTM's brain/memory (256 numbers)

# Two inputs: the question (for the encoder) and the shifted reply (for the decoder)
enc_input = layers.Input(shape=(MAX_TOKENS,), name='encoder_input')
dec_input = layers.Input(shape=(MAX_TOKENS + 1,), name='decoder_input')

'''Let's pretend our mini example has MAX_TOKENS = 4:

Question (enc_input): "how are you" 
→
→ [12, 45, 7, 0] (4 word IDs)
Reply (dec_input): "<sos> i am good" 
→
→ [1, 20, 33, 88, 0] (5 word IDs)
None in shapes simply means "any number of sentences at once" (e.g., 1 sentence or 32 sentences)'''











# ONE embedding layer, shared by encoder and decoder: word number -> 128 numbers.
# mask_zero=True tells the LSTMs to ignore <pad> positions.
embedding = layers.Embedding(V, EMB_DIM, mask_zero=True, name='embedding')

'''What it does: Builds a lookup table with 8000 rows and 128 columns. Each word ID  looks up its 128 meaning numbers.
Variables:
V = 8000: total rows in the table.
EMB_DIM = 128: numbers per word.
mask_zero=True: tells the LSTM "if you see 0 (<pad>), ignore it!"
Output (embedding): A reusable layer (not numbers yet, just the lookup machine) '''








# ENCODER: reads the question. return_state=True gives its final memory (h and c).
encoder_lstm = layers.LSTM(UNITS, return_state=True, name='encoder_lstm')


'''What it does: Builds the "Reader" brain with 256 memory cells.
Variables: return_state=True means "give me your final summary memory when you finish reading."
Output (encoder_lstm): An LSTM layer ready to read.'''



_, state_h, state_c = encoder_lstm(embedding(enc_input))


'''embedding(enc_input): turns 4 word IDs (None, 4) into 4 vectors of 128 numbers 
→
→ Shape (None, 4, 128).

  
encoder_lstm(...): reads all 4 words one by one and returns 3 things:
  
  

  
_: all intermediate step outputs (we throw this away with _ because we only want the final summary!).

  
state_h: Short-term memory (what the question means right now) 
→
→ Shape (None, 256).

  
state_c: Long-term memory (important context kept from earlier in the question) 
→
→ Shape (None, 256).

1. outputs
Contains the information produced by the LSTM at every time step (every word) while reading the sentence.
2. state_h (Hidden State)
Contains the LSTM's final representation of what it has understood after reading the entire sentence.
3. state_c (Cell State)
Contains the LSTM's final internal memory, which carries useful information accumulated while reading the sentence.

'''





# DECODER: writes the reply. return_sequences=True gives one output per position.
# initial_state starts the decoder with the encoder's memory.
decoder_lstm = layers.LSTM(UNITS, return_sequences=True, return_state=True, name='decoder_lstm')


'''What it does: Builds the "Writer" brain with 256 memory cells.
Variables:
return_sequences=True: "give me an output at EVERY word position (all 5 slots), not just the end!"

True = Output of every token.4 words aer jonno 4 ta 256 number sperarately 

False = Only the final output. whole word er jonno 1 single 256 units





return_state=True: also returns its final memory (needed later when chatting).
Output (decoder_lstm): An LSTM layer ready to write.
return_state=True tells TensorFlow:

"Along with the output, also give me the final hidden state and cell state.

Hidden State (h)
short tterm what its using right now

The LSTM's final representation of what it has understood.
Cell State (c)
long term memory keepingthe big idea of thewhole sentence





The LSTM's final internal memory, carrying information through the sequence.


It processes four tokens:
Input tokens
4 tokens

<SOS>


256
numbers

I


256
numbers

am


256
numbers

fine


256
numbers


4 output vectors × 256 numbers

Without return_sequences=True, it would return only the final output vector.
'''






dec_outputs, _, _ = decoder_lstm(embedding(dec_input), initial_state=[state_h, state_c])


'''1. embedding(dec_input)

Converts the Decoder's word IDs into vectors.

If we have 4 words and an embedding dimension of 128:

(1, 4, 128)

2. initial_state=[state_h, state_c]

Gives the Decoder the Encoder's final memory.

The Decoder doesn't start from zero. It starts with the information processed by the Encoder.

3. dec_outputs

Contains the output at every word position.

If we have 4 positions and 256 LSTM units:

(1, 4, 256)

Each position gets its own 256-number output vector.






'''



# OUTPUT: for each position, a probability for every one of the 8000 words.
output_dense = layers.Dense(V, activation='softmax', name='output_dense')
'''
What it does: Builds a scorer that converts 256 thought numbers into 8000 word scores.
Variables: activation='softmax' turns scores into probabilities between 0 and 1 that add up to 100% (e.g., "i" = 70%, "we" = 10%, ...).

'''


probs = output_dense(dec_outputs)

'''
What it does: Runs dec_outputs (None, 5, 256) through output_dense.
Output (probs): Shape (None, 5, 8000)
For each of the 5 positions, you get 8,000 probabilities (one for every word in the dictionary)!

'''


model = keras.Model([enc_input, dec_input], probs, name='seq2seq')
'''
What it does: Connects the 2 inputs ([enc_input, dec_input]) to the final output (probs) into one complete neural network called model.

'''

model.summary()
'''
Output: Prints a table in your terminal showing every layer name, its output shape, and how many trainable weights it has.

'''

# Start the embedding from our Word2Vec table instead of random numbers
model.get_layer('embedding').set_weights([embedding_init])
'''
What it does:
model.get_layer('embedding') grabs our 8000 × 128 lookup table.
.set_weights([embedding_init]) replaces its random starting numbers with our smart Word2Vec vectors (embedding_init, shape (8000, 128)), so the model already knows similar words (like "hi" and "hello") before training even starts!

'''
print("Embedding initialised from Word2Vec.")


'''
enc_input  (None, 4)
    │
    ▼  embedding
(None, 4, 128) ──▶ encoder_lstm ──▶ state_h (None, 256), state_c (None, 256)
                                            │
                                            ▼ (initial_state)
dec_input  (None, 5) ──▶ embedding ──▶ decoder_lstm ──▶ dec_outputs (None, 5, 256)
                                                               │
                                                               ▼ output_dense
                                                        probs (None, 5, 8000)

'''





































# 13. TRAIN THE MODEL
# ------------------------------------------------------------------------------
# Loss: cross-entropy. Ignore <pad> positions so filler doesn't count as error.
loss_fn = keras.losses.SparseCategoricalCrossentropy(ignore_class=0)
'''
Question: How are you?

Correct answer: I am fine.
First, understand what Loss means.

Imagine your model predicts:
Word	Model probability
I	20%
We	60%
You	20%

But the correct answer from your dataset is I.

The model predicted We, but the correct answer was I.

So the loss function calculates how wrong the prediction was.

Cross-entropy measures the difference between the model's predicted probabilities and the correct answer.


'''

# Optimizer: Adam nudges the weights after each batch to reduce the loss.
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss=loss_fn)

'''

dam optimizer to use backpropagation-calculated gradients and gradient descent to update the model's weights and minimize the loss.
- Adam: Optimizer that uses gradients to update weights.
- Learning rate (1e-3): Controls the size of each weight update.
- loss_fn: Measures how far the model's predictions are from the actual values.




'''

# Train. validation_split=0.1 holds back 10% of pairs to check the model
# on examples it hasn't learned from.
SUBSET = 40000  
'''choosing 40,000 question-answer pairs from your dataset.'''                   
 # CPU is slow, so start with a subset  

'''enc_x	Questions, e.g. How are you?
    dec_x	Shifted answers, e.g. START, I, am, fine


    dec_x = [START, I, am, fine]

dec_y = [I, am, fine, END]

Remember, the decoder needs the encoder's question context and the previous answer tokens.'''    
history = model.fit(
    [enc_x[:SUBSET], dec_x[:SUBSET]],   # the inputs: question and shifted reply
    dec_y[:SUBSET],                     # the target: the correct next words
    batch_size=64,# 40,000 examples at once, the model processes 64 examples in one batch.
    epochs=5,
    validation_split=0.1,  #10% is reserved for validation. 
    
    verbose=2,                          # It prints one summary line per epoch.
)
'''validation_split=0.1,  #10% is reserved for validation.  
model trains on 36,000 examples and checks its performance on 4,000 examples it didn't train on.

It repeats this process for 5 epochs.''' 



model.save('seq2seq.keras')
print("Saved model -> seq2seq.keras")
print("Final training loss:", history.history['loss'][-1])
print("Final validation loss:", history.history['val_loss'][-1]) #This tells us how much error the model makes on validation data (separate data that wasn't used to train the model).

print("__________________14____________________")




# ------------------------------------------------------------------------------
# 14. CHAT (generate a reply one word at a time)
# ------------------------------------------------------------------------------
import numpy as np
from collections import defaultdict

# Lookup: stem -> the most common ORIGINAL word for it
# (so the reply shows 'happiness' instead of 'happi')
stem_counts = defaultdict(Counter)

'''defaultdict(Counter, {
    'play': Counter({
        'playing': 5,
        'played': 3,
        'plays': 2
    }),

    'happi': Counter({
        'happiness': 8,
        'happily': 3,
        'happier': 1
    }),

    'run': Counter({
        'running': 6,
        'runs': 4,
        'runner': 2
    })
})'''



for q, r in pairs:
    for word in tokenize(clean_text(q)) + tokenize(clean_text(r)):
        stem_counts[stemmer.stem(word)][word] += 1



''' 
pairs = [
    ("how are you", "i am fine"),
    ("i am playing", "that is good"),
    ("how are you", "i am happy")
] 

tokenize(clean_text(q)) + tokenize(clean_text(r))= ["how", "are", "you", "i", "am", "fine"]

stem_counts["play"]["playing"] += 1
{
    "i": Counter({"i": 2}),
    "am": Counter({"am": 2}),
    "play": Counter({
        "playing": 5,
        "played": 3,
        "plays": 2
    }),
    "that": Counter({"that": 1}),
    "is": Counter({"is": 1}),
    "good": Counter({"good": 1})
}



'''







stem_to_word = {s: c.most_common(1)[0][0] for s, c in stem_counts.items()}


''' 
For every stem, find the original word used most frequently and save it in a new dictionary.

For example, if the chatbot generates happi, we can convert it back to happiness instead of showing the stem.

'''

# Two smaller models, built from the trained layers:
#   encoder_model: question -> memory (h, c)           (runs once per message)
#   decoder_step:  (one word, h, c) -> (probs, h, c)   (runs once per reply word)

'''Your LSTM maintains two types of memory:
- Hidden state (h): information representing what the LSTM has understood so far.
- Cell state (c): longer-term memory that the LSTM maintains.'''


UNITS = 256
emb = model.get_layer('embedding')
enc_lstm = model.get_layer('encoder_lstm')
dec_lstm = model.get_layer('decoder_lstm')
out_dense = model.get_layer('output_dense')

''' 

embedding	Word ID → 128 numbers
encoder_lstm	Reads the question
decoder_lstm	Generates the answer
output_dense	Predicts the next word
get_layer() means:

"Go inside my trained model and give me the layer with this name.

'''








enc_in = layers.Input(shape=(None,))
_, enc_h, enc_c = enc_lstm(emb(enc_in))
encoder_model = keras.Model(enc_in, [enc_h, enc_c])





''' 

┌─────────────────────────────┐
│          enc_in             │
├─────────────────────────────┤
│  [[12, 45, 7, 0, 0, 0, ...]]│
└─────────────────────────────┘
12 = how
45 = are
7 = you
0 = padding

'''
#
''' 
Imagine the user enters "How are you?".

Step 1: emb(enc_in)

Input word IDs:
[[12, 45, 7]]



After embedding (each word becomes 128 numbers):
emb(enc_in)

Shape: (1, 3, 128)

[
  [
    [0.12, 0.45, ... 128 numbers],  # how
    [0.21, 0.33, ... 128 numbers],  # are
    [0.55, 0.67, ... 128 numbers]   # you
  ]
]


Step 2: enc_lstm(...)

The LSTM reads those 3 word vectors and returns three things:
outputs, enc_h, enc_c



Step 3: What do the three outputs look like?
1. _ → Outputs
Shape: (1, 3, 256)
[
  [256 numbers],  # after reading how
  [256 numbers],  # after reading are
  [256 numbers]   # after reading you
]


All three time-step outputs. We discard them using _.


2. enc_h → Final hidden state
Shape: (1, 256)
[[0.12, -0.34, 0.56, ..., 256 numbers]]



The final representation after reading the question.


3. enc_c → Final cell state
Shape: (1, 256)
[[0.23, 0.41, -0.18, ..., 256 numbers]]
'''







step_word = layers.Input(shape=(1,))
step_h = layers.Input(shape=(UNITS,))
step_c = layers.Input(shape=(UNITS,))



'''
Input 1: step_word
Shape: (1, 1)
The previous word's ID.
[[2]]  # <SOS>





Input 2: step_h
Shape: (1, 256)
The previous hidden state.
[[0.12, -0.34, 0.56, ...]]





Input 3: step_c
Shape: (1, 256)
The previous cell state.
[[0.23, 0.41, -0.18, ...]]





Why do we need these three?

Imagine the decoder is trying to generate:

"I am fine."

It needs:
1. The previous word to know what comes next.
2. Hidden state to carry its current representation.
3. Cell state to carry its longer-term memory.



'''

step_out, new_h, new_c = dec_lstm(emb(step_word), initial_state=[step_h, step_c])

'''1. emb(step_word) → Converts the previous word ID into 128 numbers.
2. initial_state=[step_h, step_c] → Gives the LSTM its previous memory (hidden + cell state).
3. dec_lstm() → Processes the word using that memory.
It returns three things:
- step_out → Output representation (256 numbers).
- new_h → Updated hidden state (256 numbers).
- new_c → Updated cell state (256 numbers).
One-line note: The Decoder LSTM takes the previous word and previous memory, processes them, and returns an output plus updated memory for the next word.'''


decoder_step = keras.Model([step_word, step_h, step_c],
                           [out_dense(step_out), new_h, new_c])


def reply(message):
    stems = stem_tokens(tokenize(clean_text(message)))[:MAX_TOKENS]
    '''Input: "I am playing football"

After cleaning and tokenizing

["i", "am", "playing", "football"]

After stemming (illustrative)

["i", "am", "play", "footbal"'''
    if not stems:
        return "..."
    # Words -> numbers. Unknown words become <unk> (1).
    ids = np.array([to_ids(stems)], dtype='int32')

    '''stems = ["i", "am", "play"]
ids = [[12, 25, 48]]np.array() converts the IDs into a NumPy array.'''

    # 1. Read the question into memory.
    h, c = encoder_model.predict(ids, verbose=0)

    '''The encoder reads the entire input sentence and creates two memories:
- h → Hidden state.
- c → Cell state.
Think of these as the encoder's summary of the user's message.

verbose=0 means don't display progress information.'''

    # 2. Start with <sos> and generate one word at a time.
    previous = np.array([[SOS]], dtype='int32')
    answer = []

    '''SOS → Special Start Of Sentence token.
previous → Tells the decoder to start generating.

answer = [] → Empty list where generated words will be stored.'''
    for _ in range(MAX_TOKENS + 1):              # limit, so it never runs forever
        probs, h, c = decoder_step.predict([previous, h, c], verbose=0)
        '''This is the main step.

The decoder receives:
1. previous → Previous word.
2. h → Previous hidden state.
3. c → Previous cell state.
It returns:
- probs → Probability of every possible next word.
- h → Updated hidden state.
- c → Updated cell state.'''




        probs = probs[0, -1].copy()
        probs[[PAD, UNK, SOS]] = 0               # never output filler, unknown or start
        next_id = int(np.argmax(probs)) 
                 # the most likely next word
                # pyrefly: ignore[parse-error]
                '''Finds the ID of the word with the highest probability.

                    Example:
                    Word	Probability
                    hello	0.70
                    hi	0.20
                    goodbye	0.10
                '''



        if next_id == EOS:                       # the model says "I'm done"
            break
        answer.append(id2word[next_id])
        previous = np.array([[next_id]], dtype='int32')   # feed its own guess back in

    # 3. Stems -> readable words
    return ' '.join(stem_to_word.get(w, w) for w in answer) or "..."

# Try it
for msg in ["hi", "how are you", "where is the car"]:
    print(f"You: {msg}")
    print(f"Bot: {reply(msg)}\n")
