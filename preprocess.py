import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

SPAM_SIGNAL_KEYWORDS = [
    "lottery", "winner", "won", "kyc", "urgent", "blocked", "suspended",
    "cashback", "click", "free", "prize", "jackpot", "otp", "pin",
    "password", "customs", "telegram", "whatsapp", "crypto", "bitcoin",
    "loan", "voucher", "refund", "guaranteed", "processing fee",
    "registration fee", "expire", "expiring", "limited time", "verify",
    "claim", "bonus", "discount", "congratulations", "deactivate"
]

def clean_text(text: str) -> str:
    """
    Email text ko clean karne ka function:
    1. Lowercase me convert karta hai
    2. URLs ko 'urltoken' me replace karta hai (taaki link presence ka signal rahe)
    3. Numbers aur special characters hatata hai
    4. Tokenization + Stop words removal
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    # Links spam ka strong signal hote hain, isliye unhe ek common token dete hain
    text = re.sub(r"http\S+|www\S+", " urltoken ", text)
    # Currency / money signals preserve karein
    text = re.sub(r"(rs\.?|inr|\$|₹)", " moneytoken ", text)
    # Special characters aur digits hatana
    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = text.split()
    cleaned_tokens = [
        word for word in tokens
        if word not in ENGLISH_STOP_WORDS and len(word) > 1
    ]
    return " ".join(cleaned_tokens)


def extract_suspicious_signals(text: str) -> list:
    """
    Email ke andar suspicious indicators (links, urgency, scam keywords) dhoondhta hai.
    """
    if not isinstance(text, str):
        return []

    lower_text = text.lower()
    signals = []

    if re.search(r"http\S+|www\S+", lower_text):
        signals.append("Suspicious external link / URL detected")

    found_kw = [kw for kw in SPAM_SIGNAL_KEYWORDS if kw in lower_text]
    if found_kw:
        signals.append("Trigger keywords: " + ", ".join(sorted(set(found_kw))[:8]))

    if re.search(r"(!{2,}|URGENT|ALERT|WINNER|FREE|FINAL NOTICE)", text):
        signals.append("High-urgency / ALL-CAPS promotional formatting")

    if re.search(r"(enter your pin|share otp|bank details|card details|verify your password)", lower_text):
        signals.append("Sensitive info request (OTP / PIN / Password / Bank details)")

    return signals
