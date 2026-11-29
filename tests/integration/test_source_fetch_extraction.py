"""Extraction tests for the source fetch adapter.

Fixtures are inline HTML strings, so nothing here touches the network and every
expectation is stable.
"""
import pytest

from app.repositories.fetching.html_extraction import extract, parse_date

ARTICLE = """<!doctype html>
<html lang="en-GB">
<head>
  <title>Site chrome title</title>
  <meta property="og:title" content="The Real Headline">
  <meta property="og:site_name" content="Example Journal">
  <meta name="author" content="A. Writer">
  <meta property="article:published_time" content="2024-03-05T10:00:00Z">
</head>
<body>
  <header><h1>Example Journal</h1><nav><a href="/">Home</a> <a href="/about">About</a></nav></header>
  <div class="sidebar"><a href="/a">Related one</a><a href="/b">Related two</a></div>
  <article>
    <h1>The Real Headline</h1>
    <p>The first paragraph explains the thing, with <strong>emphasis</strong> and a
       link to <a href="/x">a source</a>.</p>
    <p>The second paragraph continues it.</p>
    <h2>A subheading</h2>
    <ul><li>First item</li><li>Second item</li></ul>
    <blockquote>A quotation that is part of the document.</blockquote>
  </article>
  <aside><p>Subscribe to our newsletter for more.</p></aside>
  <footer><p>Copyright Example Journal.</p></footer>
</body>
</html>"""


def test_article_text_excludes_chrome():
    page = extract(ARTICLE)

    assert "The first paragraph explains the thing" in page.text
    assert "The second paragraph continues it." in page.text
    assert "A subheading" in page.text
    assert "First item" in page.text
    assert "A quotation that is part of the document." in page.text
    # Chrome: site header, sidebar links, newsletter aside, footer.
    assert "Copyright" not in page.text
    assert "Subscribe to our newsletter" not in page.text
    assert "Related one" not in page.text


def test_declared_metadata_is_preferred_over_document_title():
    page = extract(ARTICLE)

    assert page.title == "The Real Headline"
    assert page.site_name == "Example Journal"
    assert page.author == "A. Writer"
    assert page.published_at is not None
    assert page.published_at.isoformat() == "2024-03-05T10:00:00+00:00"
    assert page.language == "en-GB"


def test_json_ld_supplies_author_and_date_when_meta_is_absent():
    html = """
    <html><head><title>JSON-LD article</title>
    <script type="application/ld+json">
    {"@context":"https://schema.org","@graph":[
      {"@type":"Article","author":[{"@type":"Person","name":"First Author"},
                                   {"@type":"Person","name":"Second Author"}],
       "datePublished":"2023-11-02T08:30:00+02:00",
       "publisher":{"@type":"Organization","name":"Example Press"}}]}
    </script></head>
    <body><article><p>Body text from the article.</p></article></body></html>
    """
    page = extract(html)

    assert page.author == "First Author, Second Author"
    assert page.published_at is not None
    assert page.published_at.isoformat() == "2023-11-02T06:30:00+00:00"
    assert page.site_name == "Example Press"
    assert page.title == "JSON-LD article"


def test_malformed_json_ld_is_ignored_not_fatal():
    html = """
    <html><head><title>Broken JSON-LD</title>
    <script type="application/ld+json">{not valid json at all</script></head>
    <body><p>Still readable.</p></body></html>
    """
    page = extract(html)

    assert page.title == "Broken JSON-LD"
    assert page.text == "Still readable."
    assert page.author is None


def test_entities_are_decoded():
    page = extract("<html><body><p>Ben &amp; Jerry&rsquo;s M&uuml;ller &#8212; fine.</p></body></html>")

    assert "Ben & Jerry" in page.text
    assert "Müller" in page.text
    assert "— fine." in page.text


def test_malformed_markup_is_survivable():
    html = "<html><body><div><p>Unclosed paragraph<p>Second<p>Third"
    page = extract(html)

    assert "Unclosed paragraph" in page.text
    assert "Third" in page.text


def test_page_without_prose_yields_empty_text():
    page = extract("<html><head><title>Empty</title></head><body><div id='app'></div></body></html>")

    assert page.text == ""
    assert page.title == "Empty"


def test_link_dense_container_is_not_chosen_as_the_article():
    html = """
    <html><body>
      <div class="index"><a href="/1">One</a><a href="/2">Two</a><a href="/3">Three</a></div>
      <div class="story"><p>This is the sentence that matters, and it is long enough.</p></div>
    </body></html>
    """
    page = extract(html)

    assert "the sentence that matters" in page.text
    assert "One Two Three" not in page.text


@pytest.mark.parametrize("raw,expected", [
    ("2024-03-05", "2024-03-05T00:00:00+00:00"),
    ("2024-03-05T10:00:00Z", "2024-03-05T10:00:00+00:00"),
    ("2024-03-05T10:00:00-05:00", "2024-03-05T15:00:00+00:00"),
    ("5 March 2024", "2024-03-05T00:00:00+00:00"),
    ("March 5, 2024", "2024-03-05T00:00:00+00:00"),
])
def test_declared_dates_are_parsed(raw, expected):
    parsed = parse_date(raw)

    assert parsed is not None
    assert parsed.isoformat() == expected


@pytest.mark.parametrize("raw", [None, "", "yesterday", "2024-13-45", "not a date"])
def test_undeclared_or_unparsable_dates_yield_none(raw):
    assert parse_date(raw) is None


def test_title_spanning_lines_is_flattened():
    page = extract("<html><head><title>First line\n  - Second line</title></head>"
                   "<body><p>Body.</p></body></html>")

    assert page.title == "First line - Second line"


def test_source_newlines_inside_a_paragraph_are_collapsed():
    html = ("<html><body><article><p>First half of a sentence\n"
            "   and the rest of it.</p><p>Second paragraph.</p></article></body></html>")
    page = extract(html)

    assert page.text.splitlines() == [
        "First half of a sentence and the rest of it.",
        "Second paragraph.",
    ]
