"""Text processing shared by train.py and app.py, so both treat words the same way."""
import re

# Common words that say nothing about the topic. Without this list, any
# question containing "what is the" would look like a question about fees.
STOPWORDS = {
    'a', 'an', 'the', 'is', 'are', 'am', 'was', 'be', 'to', 'of', 'for', 'in',
    'on', 'at', 'and', 'or', 'i', 'me', 'my', 'we', 'you', 'your', 'it',
    'this', 'that', 'do', 'does', 'did', 'can', 'could', 'will', 'would',
    'should', 'what', 'how', 'when', 'where', 'who', 'which', 'there',
    'have', 'has', 'please', 'tell', 'about', 'want', 'need', 'get',
    'any', 'with', 'from', 'by', 'give', 'know',
    'like', 'more', 'explain', 'details', 'information', 'info', 'someone',
    'if', 'as', 'so', 'us', 'our', 'they', 'their', 'here', 'also', 'just',
    'much', 'often', 'next', 'year',
    's', 't', 'm', 're', 'll',  # left over from what's, don't, I'm, you're, I'll
    # The college's own name appears in questions on every topic
    'college', 'campus', 'university', 'school', 'harlan', 'ridge', 'hru',
}

# "tell me about the college" is made only of stopwords, so mark it as a topic
ABOUT_COLLEGE = re.compile(
    r'\b(?:about|what is|what s)\s+(?:the |this |your )?'
    r'(?:college|university|school|harlan ridge(?: university)?|hru)\s*$')


def tokenize(text):
    """Lowercase the text, strip punctuation, stopwords and plural endings."""
    text = re.sub(r'(?<=\w)\.(?=\w)', '', text.lower())     # m.b.a -> mba
    text = re.sub(r'[^a-z0-9]+', ' ', text).strip()
    text = ABOUT_COLLEGE.sub('aboutcollege', text)
    words = [w for w in text.split() if w not in STOPWORDS]
    return [w[:-1] if len(w) > 3 and w.endswith('s') and not w.endswith('ss') else w
            for w in words]


def mostly_known(text, words):
    """True if the bot knows more than half of the meaningful words in the text."""
    tokens = set(tokenize(text))
    known = tokens & set(words)
    return len(known) * 2 > len(tokens)


def bag_of_words(text, words):
    tokens = set(tokenize(text))
    return [1 if word in tokens else 0 for word in words]
