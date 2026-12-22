"""The collaborators route handlers receive through Depends, so tests override them instead of patching modules."""

from citesearch.ground_service import Retriever
from citesearch.retrieve import retrieve


def get_retriever() -> Retriever:
    return retrieve
