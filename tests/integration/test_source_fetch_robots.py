"""robots.txt matching tests.

The standard library matches group names by substring, which makes a group for ``Fetch``
apply to ``forgetful-source-fetcher``. These tests pin the RFC 9309 behaviour the adapter
relies on: exact product-token match, ``*`` fallback, longest path match, and ``Allow``
winning a tie.
"""
import pytest

from app.repositories.fetching.robots import parse_robots, product_token

UA = "forgetful-source-fetcher/1.0 (+https://example.test/bot)"


def test_product_token_strips_version_and_comment():
    assert product_token(UA) == "forgetful-source-fetcher"
    assert product_token("PlainName") == "plainname"


def test_group_name_must_match_the_token_not_a_substring():
    # A host that blocks "Fetch" must not block "forgetful-source-fetcher".
    rules = parse_robots("User-agent: Fetch\nDisallow: /\n", product_token(UA))

    assert rules.allows("/wiki/Anything")


def test_star_group_applies_when_no_specific_group_exists():
    rules = parse_robots("User-agent: *\nDisallow: /private\n", product_token(UA))

    assert not rules.allows("/private/page")
    assert rules.allows("/public/page")


def test_exact_group_overrides_star():
    text = (
        "User-agent: *\nDisallow: /\n\n"
        "User-agent: forgetful-source-fetcher\nDisallow: /private\n"
    )
    rules = parse_robots(text, product_token(UA))

    assert rules.allows("/articles/one")
    assert not rules.allows("/private/one")


def test_longest_match_wins():
    text = (
        "User-agent: *\n"
        "Disallow: /docs/\n"
        "Allow: /docs/public/\n"
    )
    rules = parse_robots(text, product_token(UA))

    assert not rules.allows("/docs/internal/page")
    assert rules.allows("/docs/public/page")


def test_allow_wins_when_patterns_are_the_same_length():
    text = "User-agent: *\nDisallow: /page\nAllow: /page\n"
    rules = parse_robots(text, product_token(UA))

    assert rules.allows("/page")


def test_wildcards_and_end_anchor():
    text = (
        "User-agent: *\n"
        "Disallow: /*.pdf$\n"
        "Disallow: /scratch/*/secret\n"
    )
    rules = parse_robots(text, product_token(UA))

    assert not rules.allows("/files/report.pdf")
    assert rules.allows("/files/report.pdf.html")
    assert not rules.allows("/scratch/a/secret")
    assert rules.allows("/scratch/a/public")


def test_empty_disallow_allows_everything():
    assert parse_robots("User-agent: *\nDisallow:\n", product_token(UA)).allows("/anything")


def test_no_matching_group_allows_everything():
    rules = parse_robots("User-agent: SomeOtherBot\nDisallow: /\n", product_token(UA))

    assert rules.allows("/anything")


def test_comments_blank_lines_and_unknown_directives_are_ignored():
    text = (
        "# leading comment\n"
        "\n"
        "Sitemap: https://example.test/sitemap.xml\n"
        "User-agent: *\n"
        "Crawl-delay: 10\n"
        "Disallow: /nope  # trailing comment\n"
    )
    rules = parse_robots(text, product_token(UA))

    assert not rules.allows("/nope")
    assert rules.allows("/yes")


def test_multiple_user_agent_lines_share_one_group():
    text = "User-agent: OtherBot\nUser-agent: forgetful-source-fetcher\nDisallow: /private\n"
    rules = parse_robots(text, product_token(UA))

    assert not rules.allows("/private")


@pytest.mark.parametrize("path", ["/", "", "/a/b/c"])
def test_default_paths_are_allowed_without_rules(path):
    assert parse_robots("", product_token(UA)).allows(path)
