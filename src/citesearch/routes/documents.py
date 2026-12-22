"""HTTP face of the optional write path: /v1/documents. Mounted only when DOCUMENTS_TOKEN_FILE is set."""

from fastapi import APIRouter, Depends

from citesearch.errors_http import HttpError
from citesearch.security import Role, require

router = APIRouter(dependencies=[Depends(require(Role.DOCUMENTS))])


@router.get("/v1/documents/{document_id}")
def get_document(document_id: str) -> None:
    raise HttpError(404, "not_found")
