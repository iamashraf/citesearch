"""Makes the index the document API's: one state file, and the embeddings it was built with."""

from citesearch.config import Settings
from citesearch.index import embedding_model_name
from citesearch.index_state import get_store


def claim_index(settings: Settings) -> None:
    """Creates the state file on first start and records the embeddings backend and model in it. A later start with another pair refuses: its collection would be empty while the state says indexed."""
    wanted = {"backend": settings.embeddings_backend, "model": embedding_model_name(settings)}
    with get_store(settings.index_dir).transaction() as draft:
        if not draft.embeddings:
            draft.embeddings = wanted
            draft.mark()
        elif draft.embeddings != wanted:
            raise ValueError(f"the index was built with embeddings {draft.embeddings}, this start uses {wanted}")
