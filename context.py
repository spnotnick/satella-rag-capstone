# context.py is designed to provide functions to main.py to break down full articles, rate the paragraphs, and return only the best articles for context
import math
import re
from collections import Counter

import zimhelper

ARTICLES, PARAGRAPHS = 3, 3
STOP = set("""who what when where which why how does did was were are the and with from that this
about tell many much have has had into than then them they their there these those been being""".split())
HINTS = [(("who",), lambda paragraph: len(re.findall(r"(?<=[a-z,] )[A-Z][a-z]+", paragraph)) >= 2),
         (("when", "what year"), lambda paragraph: re.search(r"\b(1[0-9]{3}|20[0-9]{2})\b", paragraph)),
         (("how many", "how much", "how tall", "how long", "how old", "how big"), lambda paragraph: re.search(r"\d", paragraph))]


def stems(text):
    return {word[:5] for word in re.findall(r"[a-z0-9]+", text.lower()) if len(word) > 3 and word not in STOP}


def get_articles(question):
    words = [word for word in re.findall(r"[A-Za-z0-9]+", question) if len(word) > 2 and word.lower() not in STOP] or [question]
    titles = zimhelper.search(" ".join(words), 10)
    if not titles:
        titles = [title for title, _ in Counter(title for word in words for title in zimhelper.search(word, 10)).most_common(10)]
    question_stems = stems(question)
    return sorted(titles, key=lambda title: -len(question_stems & stems(title)))[:ARTICLES]


def best_paragraphs(question, articles):
    paragraphs = []
    for title, text in articles:
        lines = [line for line in text.split("\n") if len(line.split()) > 8 and not line.startswith("=")]
        paragraphs += [(title, index, line) for index, line in enumerate(lines)]

    question_stems, paragraph_stems = stems(question), [stems(paragraph) for _, _, paragraph in paragraphs]
    hint = next((test for starts, test in HINTS if question.lower().startswith(starts)), lambda paragraph: False)

    def score(i):
        title, index, paragraph = paragraphs[i]
        rarity = sum(math.log(len(paragraphs) / sum(word in s for s in paragraph_stems)) for word in question_stems & paragraph_stems[i])
        return rarity + (index < 2) + 0.5 * len(question_stems & stems(title)) + bool(hint(paragraph))

    scored = sorted(range(len(paragraphs)), key=score, reverse=True)[:PARAGRAPHS]
    return [paragraphs[i] for i in scored]


def get_context(question):
    articles = []
    for article in get_articles(question):
        try: title, text, url = zimhelper.get_article(article)  # title, text, url
        except (LookupError, ValueError): continue
        articles.append((title, text))

    paragraphs = best_paragraphs(question, articles)
    if not paragraphs:
        return f"No context found for question '{question}'"
    return "\n\n".join(f"[{title}] {paragraph}" for title, _, paragraph in paragraphs)