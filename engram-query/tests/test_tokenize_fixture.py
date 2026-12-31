"""Exercise tokenization on mixed scripts and deterministic random strings."""
import random
import re

from cognition.engram_query.hybrid import tokenize

SEED = 906
RANDOM_CASES = 2000

NAMED = [
    "",
    " ",
    "\t\n\r  　",
    "Fix the failing deploy",
    "the v2 parser broke on 42 rows",
    "a b c 1 2 3 x9 9x",
    "I a 7 Z",
    "snake_case kebab-case dot.case CamelCase ALLCAPS",
    "foo/bar\\baz:qux;quux,corge.grault!garply?waldo",
    "(paren) [bracket] {brace} <angle> \"quote\" 'tick' `back`",
    "e-mail: someone@example.invalid, url: https://example.invalid/a?b=1&c=2",
    "3.14159 1e10 0x1F -7 +8 1,000,000",
    "İstanbul İ İI i̇",
    "5K Kelvin K",
    "Straße naïve café über ÉCOLE",
    "ẞ ß SS",
    "ΣΙΣΥΦΟΣ σοφός",
    "日本語のテスト abc 中文",
    "العربية abc עברית",
    "Русский текст ok",
    "emoji \U0001f642 between \U0001f680words",
    "ﬃ ﬁx Ⅰ ⅰ Ⓐ ＡＢ",
    "１２ ١٢ ² ⁵ digits",
    "tab\tseparated\nline para end",
    "a" * 50 + " " + "9" * 30,
]

ALPHABET = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    "      \t\n.,;:!?-_/\\()[]{}'\"@#$%^&*+=<>|~`"
    "İKßẞΣσéÉüÜı̇"
    "日本語テاעРд 　 "
    "ﬃⅠＡ１١²\U0001f642\U0001f680"
)


def test_tokenization_on_mixed_scripts():
    rng = random.Random(SEED)
    texts = list(NAMED)
    for _ in range(RANDOM_CASES):
        texts.append("".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 40))))
    for text in texts:
        parts = re.split(r"[^a-z0-9]", text.lower())
        assert tokenize(text) == [p for p in parts if len(p) > 1 or p.isdigit()]
    assert tokenize("Kelvin") == ["kelvin"]
    assert tokenize("İstanbul") == ["stanbul"]
