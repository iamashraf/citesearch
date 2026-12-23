"""Cases of the v0.4 amendment that need as_of. This provider declares supports.as_of false, so each is a skip with its reason; the 422 path they would meet is tested in test_documents_retain_routes.py."""

import pytest

NEEDS_AS_OF = "supports.as_of is false: a request with as_of is 422 unsupported_field (E2 allows retain without as_of)"


@pytest.mark.skip(reason=NEEDS_AS_OF)
@pytest.mark.parametrize("case", ["E-06", "E-07", "E-08", "E-09", "E-10", "E-15 as_of", "E-22 as_of", "E-26", "E-27", "E-46", "E-59 as_of"])
def test_as_of_case(case):
    raise AssertionError(case)
