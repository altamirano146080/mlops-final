"""Modal deployment for the Earthquake Significance FastAPI service using a registry Docker image."""

import os

import modal

DOCKER_IMAGE = os.environ["DOCKER_IMAGE"]

app = modal.App("mlops-final-api")
image = modal.Image.from_registry(DOCKER_IMAGE)


@app.function(image=image, max_containers=1)
@modal.asgi_app()
def fastapi_app():
    from mlops_final.api import create_app

    return create_app()
