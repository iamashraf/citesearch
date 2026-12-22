"""The Chroma rows of one document revision: ids, chunk text and the metadata that readers filter on."""

from langchain_core.documents import Document

from citesearch.documents_record import DocumentRecord
from citesearch.index import chunk_documents


def source_urn(document_id: str) -> str:
    return f"urn:citesearch:doc:{document_id}"


def row_id_prefix(document_id: str, token: str) -> str:
    return f"doc:{document_id}:{token}:"


def row_documents(record: DocumentRecord, token: str, embedding_model: str) -> tuple[list[str], list[Document]]:
    """Row ids carry the accept token, so revisions of one id never share a row. The token also rides in the metadata, which is how a reader tells live rows from the rest."""
    source = Document(
        page_content=record.text,
        metadata={
            "source": source_urn(record.id),
            "source_doc_id": record.id,
            "content_format": "markdown",
            "labels": "|".join(record.labels),
            "effective_date": record.effective_date,
            "superseded_by": "",
            "title": record.text.partition("\n")[0].removeprefix("# "),
            "doc_id": record.id,
            "doc_token": token,
            "doc_revision": record.revision,
            "record_sha256": record.record_sha256,
        },
    )
    chunks = chunk_documents([source], embedding_model)
    return [f"{row_id_prefix(record.id, token)}{chunk.metadata['chunk_index']}" for chunk in chunks], chunks
