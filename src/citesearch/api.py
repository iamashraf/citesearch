"""The uvicorn target (citesearch.api:app)."""

from citesearch.app import create_app

app = create_app()
