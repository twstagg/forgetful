"""Bibliographic details for a work that a document or a file records.

A captured source is not just a URL. Citing one control inside a 492 page standard needs
the work's title, who wrote it, when, which edition, who published it, an identifier such
as a DOI or ISBN, and where inside the work the cited passage sits. Those are the fields a
citation format asks for, and they belong to the record rather than to a URL field.

The shape is a JSON object rather than a column per field, following the skill metadata
precedent in this codebase. Two of the fields are not scalar: authors is a list, and
identifiers is an open map (doi, isbn, oclc, ark, and others), so a fixed column per
identifier kind would be either incomplete or mostly null. Validation is strict so a
malformed record is rejected at the write boundary rather than stored and discovered later.
"""
from pydantic import BaseModel, ConfigDict, Field, field_validator

PUBLICATION_TITLE_MAX_LENGTH = 500
PUBLICATION_AUTHOR_MAX_LENGTH = 200
PUBLICATION_AUTHORS_MAX_COUNT = 20
PUBLICATION_EDITION_MAX_LENGTH = 100
PUBLICATION_PUBLISHER_MAX_LENGTH = 500
PUBLICATION_IDENTIFIER_MAX_LENGTH = 200
PUBLICATION_IDENTIFIERS_MAX_COUNT = 10
PUBLICATION_LOCATOR_MAX_LENGTH = 200

_IDENTIFIER_KEY_PATTERN = r"^[a-z][a-z0-9_.-]*$"


class Publication(BaseModel):
    """Structured publication details.

    Example for a control inside a large standard:

        Publication(
            title="Security and Privacy Controls for Information Systems and Organizations",
            authors=["Joint Task Force"],
            year=2020,
            edition="Revision 5",
            publisher="NIST",
            identifiers={"doi": "10.6028/NIST.SP.800-53r5"},
            locator="AC-2",
        )

    ``locator`` is the position inside the work: a section label, a control identifier, a
    page or a range. It is free text because citation locators are not uniform.
    """

    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(
        default=None,
        max_length=PUBLICATION_TITLE_MAX_LENGTH,
        description="Title of the work, as published",
    )
    authors: list[str] = Field(
        default_factory=list,
        max_length=PUBLICATION_AUTHORS_MAX_COUNT,
        description="Authors or issuing bodies, in the order the work lists them",
    )
    year: int | None = Field(
        default=None,
        ge=1000,
        le=2200,
        description="Publication year",
    )
    edition: str | None = Field(
        default=None,
        max_length=PUBLICATION_EDITION_MAX_LENGTH,
        description="Edition or revision, for example 'Revision 5' or '2nd'",
    )
    publisher: str | None = Field(
        default=None,
        max_length=PUBLICATION_PUBLISHER_MAX_LENGTH,
        description="Publisher or issuing organisation",
    )
    identifiers: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Identifier scheme to value, for example {'doi': '10.6028/NIST.SP.800-53r5'} "
            "or {'isbn': '978-0-00-000000-0'}. Keys are lowercase scheme names."
        ),
    )
    locator: str | None = Field(
        default=None,
        max_length=PUBLICATION_LOCATOR_MAX_LENGTH,
        description="Position inside the work: section, control, page or range",
    )

    @field_validator("authors")
    @classmethod
    def _clean_authors(cls, authors: list[str]) -> list[str]:
        cleaned: list[str] = []
        for author in authors:
            if not isinstance(author, str):
                raise ValueError("authors must be strings")
            value = author.strip()
            if not value:
                raise ValueError("authors must not contain blank entries")
            if len(value) > PUBLICATION_AUTHOR_MAX_LENGTH:
                raise ValueError(
                    f"each author must be at most {PUBLICATION_AUTHOR_MAX_LENGTH} characters",
                )
            cleaned.append(value)
        return cleaned

    @field_validator("identifiers")
    @classmethod
    def _validate_identifiers(cls, identifiers: dict[str, str]) -> dict[str, str]:
        import re

        if len(identifiers) > PUBLICATION_IDENTIFIERS_MAX_COUNT:
            raise ValueError(
                f"at most {PUBLICATION_IDENTIFIERS_MAX_COUNT} identifiers are allowed",
            )
        pattern = re.compile(_IDENTIFIER_KEY_PATTERN)
        cleaned: dict[str, str] = {}
        for key, value in identifiers.items():
            if not isinstance(key, str) or not pattern.match(key):
                raise ValueError(
                    "identifier keys must be lowercase scheme names such as 'doi' or 'isbn'",
                )
            if not isinstance(value, str) or not value.strip():
                raise ValueError("identifier values must be non-empty strings")
            if len(value) > PUBLICATION_IDENTIFIER_MAX_LENGTH:
                raise ValueError(
                    f"identifier values must be at most {PUBLICATION_IDENTIFIER_MAX_LENGTH} characters",
                )
            cleaned[key] = value.strip()
        return cleaned

    @field_validator("title", "edition", "publisher", "locator")
    @classmethod
    def _reject_blank_strings(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("must be a non-empty string or null")
        return value.strip()
