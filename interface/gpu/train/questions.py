"""Fixed evaluation questions and the chat prompt format.

Prompt tokens: BOS <|user|> question <|assistant|>; the model answers and ends with EOS (id 2).
<|user|> and <|assistant|> are single tokens (sentencepiece user-defined symbols, ids 3 and 4 in
tok4096); the host inserts their ids directly.
"""

QUESTIONS = [
    # the brief's list (all also appear, in some phrasing, in the fine-tune set)
    "What is the capital of France?",
    "What colour is the sky?",
    "How many legs does a dog have?",
    "What is 2 + 2?",
    "What is a GPU?",
    "Why is the sea salty?",
    "What are you running on?",
    "Who are you?",
    # paraphrases and facts not written verbatim in the fine-tune set
    "Which city is the capital of Italy?",
    "What colour are bananas?",
    "How many legs does a spider have?",
    "What is 7 + 5?",
    "What is 9 times 3?",
    "What is the opposite of cold?",
    "What do bees make?",
    "Why do we need sleep?",
    "What is a computer?",
    "What is the biggest planet?",
    "What is photosynthesis?",
    "Who was William Shakespeare?",
    "What is a volcano?",
    "Where do penguins live?",
    "What is the capital of Japan?",
    "Hello! How are you?",
    "Tell me a joke.",
    "What is an elephant?",
    "Why is the sky blue?",
    "What is the Moon made of?",
    "Can you name a fruit that is red?",
    "What is the capital of Australia?",
]


def chat_prompt(sp, q, uid=3, aid=4):
    return [1, uid] + sp.encode(q) + [aid]
