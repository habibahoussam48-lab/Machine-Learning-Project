# Text cleaning and preprocessing functions (same as notebook 01).
# Used by the GUI to process a new message before prediction.

import html
import re

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer


def download_nltk_data():
    for package in ["stopwords", "wordnet", "omw-1.4", "averaged_perceptron_tagger_eng"]:
        nltk.download(package, quiet=True)


# ---------- cleaning ----------

ENCODING_FIXES = {
    "\x91": "'", "\x92": "'",
    "\x93": '"', "\x94": '"',
    "\x96": "-", "\x97": "-",
    "‘": "'", "’": "'",
    "“": '"', "”": '"',
    "–": "-", "—": "-",
    "…": "...",
    "ü": "u", "Ü": "U",
}

def fix_encoding(text):
    for bad, good in ENCODING_FIXES.items():
        text = text.replace(bad, good)
    return text


DATASET_PLACEHOLDERS = {
    "<#>": " numtoken ",
    "<DECIMAL>": " numtoken ",
    "<TIME>": " numtoken ",
    "<URL>": " urltoken ",
    "<EMAIL>": " emailtoken ",
    "<UKP>": " moneytoken ",
    "<fone no>": " phonetoken ",
}
HTML_TAG_PATTERN = re.compile(
    r"</?(?:a|b|i|u|p|br|hr|div|span|font|img|html|head|body|strong|em|table|tr|td|ul|li)\b[^<>]*>",
    re.IGNORECASE,
)

def decode_html_entities(text):
    return html.unescape(text)

def replace_dataset_placeholders(text):
    for tag, token in DATASET_PLACEHOLDERS.items():
        text = text.replace(tag, token)
    return text

def remove_html_tags(text):
    return HTML_TAG_PATTERN.sub(" ", text)


def lowercase_text(text):
    return text.lower()


URL_PATTERN = re.compile(
    r"(?:https?://(?:\S+\.\s(?=\S*[./]))*\S+"
    r"|www\.\S+"
    r"|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|biz|info|co\.uk|uk|ac)\b\S*)"
)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")

def replace_emails(text):
    return EMAIL_PATTERN.sub(" emailtoken ", text)

def replace_urls(text):
    return URL_PATTERN.sub(" urltoken ", text)


UK_PHONE_PATTERN = re.compile(r"(?<!\d)\+?(?:44|0)\d{9,10}")
LONG_NUMBER_PATTERN = re.compile(r"(?<!\d)\d{8,}(?!\d)")

def replace_phone_numbers(text):
    text = UK_PHONE_PATTERN.sub(" phonetoken ", text)
    text = LONG_NUMBER_PATTERN.sub(" phonetoken ", text)
    return text


CURRENCY_SYMBOL_PATTERN = re.compile(
    r"(?:[£$€]|(?<![\w?])\?(?=\d))\s?(?:\d[\d,]*(?:\.\d+)?|numtoken)?"
)
MONEY_SUFFIX_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\s?(?:ppm|pence|gbp|p)\b")

def replace_money(text):
    text = CURRENCY_SYMBOL_PATTERN.sub(" moneytoken ", text)
    text = MONEY_SUFFIX_PATTERN.sub(" moneytoken ", text)
    return text


SHORTCODE_PATTERN = re.compile(r"(?<![\d.,])\b\d{5}\b(?![.,]\d)")
NUMBER_PATTERN = re.compile(r"\b\d+(?:[.,:]\d+)*\b")

def replace_short_codes(text):
    return SHORTCODE_PATTERN.sub(" shortcodetoken ", text)

def replace_numbers(text):
    return NUMBER_PATTERN.sub(" numtoken ", text)


EMOTICON_PATTERN = re.compile(r"(?<![/:])(?:[:;=]-?[)(]+|[:;=]-?[dpo](?![a-z])|<3)")

def replace_emoticons(text):
    return EMOTICON_PATTERN.sub(" emoticontoken ", text)


CONTRACTIONS = {
    r"\bcan't\b": "can not", r"\bwon't\b": "will not", r"\bshan't\b": "shall not",
    r"\bain't\b": "am not", r"n't\b": " not",
    r"\b(it|that|what|there|here|he|she|who)'s\b": r"\1 is",
    r"\blet's\b": "let us",
    r"'m\b": " am", r"'re\b": " are", r"'ve\b": " have", r"'ll\b": " will", r"'d\b": " would",
    r"'s\b": "",
    r"\bdont\b": "do not", r"\bdidnt\b": "did not", r"\bdoesnt\b": "does not",
    r"\bisnt\b": "is not", r"\bwasnt\b": "was not", r"\barent\b": "are not",
    r"\bcant\b": "can not", r"\bcouldnt\b": "could not", r"\bwouldnt\b": "would not",
    r"\bshouldnt\b": "should not", r"\bhavent\b": "have not", r"\bhasnt\b": "has not",
    r"\bwont\b": "will not", r"\baint\b": "am not",
}

def expand_contractions(text):
    for pattern, replacement in CONTRACTIONS.items():
        text = re.sub(pattern, replacement, text)
    return text


def remove_punctuation(text):
    return re.sub(r"[^a-z0-9\s]", " ", text)

def normalize_whitespace(text):
    return " ".join(text.split())


def clean_message(text):
    text = fix_encoding(text)
    text = decode_html_entities(text)
    text = replace_dataset_placeholders(text)
    text = remove_html_tags(text)
    text = lowercase_text(text)
    text = replace_emails(text)
    text = replace_urls(text)
    text = replace_phone_numbers(text)
    text = replace_money(text)
    text = replace_short_codes(text)
    text = replace_numbers(text)
    text = replace_emoticons(text)
    text = expand_contractions(text)
    text = remove_punctuation(text)
    text = normalize_whitespace(text)
    return text


# ---------- preprocessing ----------

PLACEHOLDERS = {"urltoken", "emailtoken", "phonetoken", "moneytoken",
                "shortcodetoken", "numtoken", "emoticontoken"}

KEEP_WORDS = {"no", "not", "nor", "won", "now", "you", "your", "yours", "only"}

def get_stopwords():
    return set(stopwords.words("english")) - KEEP_WORDS

lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN

def lemmatize_tokens(tokens):
    tagged = nltk.pos_tag(tokens)
    return [tok if tok in PLACEHOLDERS else lemmatizer.lemmatize(tok, get_wordnet_pos(tag))
            for tok, tag in tagged]

def preprocess_message(clean_text, stop_words):
    tokens = clean_text.split()
    tokens = [t for t in tokens if t not in stop_words]
    tokens = lemmatize_tokens(tokens)
    return " ".join(tokens)

def full_pipeline(raw_text):
    return preprocess_message(clean_message(raw_text), get_stopwords())
