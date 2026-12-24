"""Makes the index the document API's: one state file, and the embeddings it was built with."""

import logging

from citesearch.config import Settings
from citesearch.documents_ledger import ledger_outside_index, replay
from citesearch.documents_rebuild import recover_swap
from citesearch.documents_scrub import scrub
from citesearch.index import embedding_model_name
from citesearch.index_state import get_store

logger = logging.getLogger(__name__)


def claim_index(settings: Settings) -> None:
    """Creates the state file on first start and records the embeddings backend and model in it. A later start with another pair refuses: its collection would be empty while the state says indexed."""
    if not get_store(settings.index_dir).snapshot() and any((settings.index_dir / name).exists() for name in (".generation", ".seeded")):
        raise ValueError("this INDEX_DIR was written by the full-mode writers (CLI, worker, seed): use a dedicated INDEX_DIR for the document API")
    recover_swap(settings)  # before anything opens Chroma: a kill mid-swap leaves INDEX_DIR without a store
    try:
        scrub(settings.index_dir)  # before anything opens Chroma: a load in the process that purged can write freed bytes back; this process never held them
    except OSError as error:
        logger.warning("vector scrub at start failed: %s", error)
    wanted = {"backend": settings.embeddings_backend, "model": embedding_model_name(settings)}
    with get_store(settings.index_dir).transaction() as draft:
        if not draft.embeddings:
            draft.embeddings = wanted
            draft.mark()
        elif draft.embeddings != wanted:
            raise ValueError(f"the index was built with embeddings {draft.embeddings}, this start uses {wanted}")
    if settings.purge_token_file is not None and not ledger_outside_index(settings):
        logger.warning("purge ledger is inside INDEX_DIR: a restore of INDEX_DIR takes the ledger back and a purged id serves again. Set PURGE_LEDGER_FILE to a path outside it")
    replay(settings)  # before anything serves: a restored state file must not bring a purged id back
