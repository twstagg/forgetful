"""Source-URL filtering for the document and file REST lists, on PostgreSQL."""

import pytest

from tests.source_url_filter_cases import (
    TestDocumentSourceUrlFilterContract as TestDocumentSourceUrlFilterContract,
)
from tests.source_url_filter_cases import (
    TestFileSourceUrlFilterContract as TestFileSourceUrlFilterContract,
)

pytestmark = [pytest.mark.e2e, pytest.mark.asyncio(loop_scope="session")]
