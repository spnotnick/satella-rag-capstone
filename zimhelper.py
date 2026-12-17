import re
from functools import cache
from html.parser import HTMLParser
from libzim.reader import Archive
from libzim.search import Query, Searcher
from libzim.suggestion import SuggestionSearcher

ZIM_FILE = "test.zim"

SKIP = {"script", "style", "table", "sup", "math", "noscript"}
BLOCK = {"p", "li", "dd", "dt", "blockquote", "div", "section", "br", "tr", "figcaption"}
HEADERS = {"h1", "h2", "h3", "h4", "h5", "h6"}

@cache
def archive():
	return Archive(ZIM_FILE)

class Extractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.lines = [""]
        self.skip_depth = 0
        self.heading_level = 0
        self.heading_text = ""

    def handle_starttag(self, tag, attrs):
        if tag in SKIP:
            self.skip_depth += 1
        elif tag in HEADERS and self.skip_depth == 0:
            self.heading_level = int(tag[1])
            self.heading_text = ""
        elif tag in BLOCK:
            self.lines.append("")

    def handle_startendtag(self, tag, attrs):
        if tag == "br":
            self.lines.append("")

    def handle_endtag(self, tag):
        if tag in SKIP:
            self.skip_depth = max(0, self.skip_depth - 1)
        elif tag in HEADERS and self.heading_level:
            title = " ".join(self.heading_text.split())
            if self.heading_level >= 2 and title:
                marks = "=" * self.heading_level
                self.lines += ["", f"{marks} {title} {marks}", ""]
            self.heading_level = 0
        elif tag in BLOCK:
            self.lines.append("")

    def handle_data(self, data):
        if self.skip_depth:
            return
        if self.heading_level:
            self.heading_text += data
        else:
            self.lines[-1] += data

def html_to_text(html):
    parser = Extractor()
    parser.feed(html)
    parser.close()
    lines = [" ".join(line.split()) for line in parser.lines]
    text = "\n".join(line for line in lines if line)
    return re.sub(r"\n(=+ .* =+)\n", r"\n\n\1\n", text).strip()

def find_article(question):
    """Returns an article given a title or search text"""
    zim = archive()
    entry = None
    for path in (question.replace(" ", "_"), question, "A/" + question.replace(" ", "_")):
        if zim.has_entry_by_path(path):
            entry = zim.get_entry_by_path(path)
            break
    if entry is None and zim.has_entry_by_title(question):
        entry = zim.get_entry_by_title(question)
    if entry is None:
        for path in SuggestionSearcher(zim).suggest(question).get_results(0, 1):
            entry = zim.get_entry_by_path(path)
    if entry is None:
        return None
    while entry.is_redirect:
        entry = entry.get_redirect_entry()
    return entry

@cache
def get_article(question):
    """Find the article, convert it from html to text, then return the text"""
    entry = find_article(question)
    if entry is None:
        return f"No article found for topic: {question}"
    html = bytes(entry.get_item().content).decode("utf-8", errors="replace")
    url = f"zim://{entry.path}"
    return entry.title, html_to_text(html), url


def search(question, limit=5):
    """Returns Titles for the provided question, up to a specified limit"""
    zim = archive()
    query = Query().set_query(question)
    results = Searcher(zim).search(query).get_results(0, limit)
    titles = []
    for result in results:
        entry = zim.get_entry_by_path(result.path)
        if not entry.title.startswith(("List of", "Index of")) and "(disambiguation)" not in entry.title:
            titles.append(entry.title)
    return titles