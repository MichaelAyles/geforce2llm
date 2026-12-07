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

# a second set (added for the 28M model), mostly new phrasings and combinations
QUESTIONS_EXTRA = [
    "What is 6 + 7?",
    "What is 8 times 4?",
    "What is 15 - 6?",
    "What is 12 divided by 3?",
    "What is 3 plus 9?",
    "How many legs does an ant have?",
    "How many legs do birds have?",
    "What is the opposite of tall?",
    "What is the opposite of empty?",
    "What is the capital of Egypt?",
    "What is the capital of Canada?",
    "Madrid is the capital of which country?",
    "Which animal says moo?",
    "Who painted the Mona Lisa?",
    "What is the largest ocean?",
    "Which is bigger, a mouse or a horse?",
    "Name an animal that can fly.",
    "What is a baby dog called?",
    "How many days are in a week?",
    "What is water made of?",
    "What colour is a frog?",
    "What is a mammal?",
    "Who was Isaac Newton?",
    "What gas do we need to breathe?",
    "What language do people speak in Spain?",
    "Is a whale a fish?",
    "What do caterpillars become?",
    "How many sides does a triangle have?",
    "What is the hottest planet?",
    "Tell me about the Moon.",
]


def chat_prompt(sp, q, uid=3, aid=4):
    return [1, uid] + sp.encode(q) + [aid]
