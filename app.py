import os
import yaml
import base64
import subprocess
import logging

logger = logging.getLogger(__name__)

from urllib.parse import quote
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from libs.electricity_meter import main

app = FastAPI(title="hazAI Camera Agent")

with open("/config/settings.yaml") as file:
    settings = yaml.safe_load(file)

cameras = settings["cameras"]
ollama = settings["ollama"]


class SnapshotRequest(BaseModel):
    camera: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/v1/cameras")
def list_cameras():
    return [
        {
            "id": camera_id,
            "name": config["name"]
        }
        for camera_id, config in cameras.items()
    ]


@app.get("/api/v1/get_current_electricity")
def get_current_electricity():

    camera = cameras["electricity-meter"]
    host = os.environ[camera["host_env"]]

    ollamaHost = os.environ[ollama["host_env"]]

    ollamaUrl = (
        f"{ollama['protocol']}://{ollamaHost}"
        f":{ollama['port']}{ollama['path']}"
    )

    model = ollama["model"]

    return main(host, ollamaUrl, model)

@app.post("/api/v1/snapshot")
def snapshot(request: SnapshotRequest):

    camera = cameras.get(request.camera)

    if camera is None:
        raise HTTPException(404, "Camera not found")

    if camera["protocol"] != "rtsp":
        raise HTTPException(501, "Unsupported protocol")

    host = os.environ[camera["host_env"]]

    username = quote(
        os.environ[camera["username_env"]], safe=""
    )

    password = quote(
        os.environ[camera["password_env"]], safe=""
    )

    url = (
        f"rtsp://{username}:{password}"
        f"@{host}:{camera['port']}"
        f"{camera['path']}"
    )

    logger.info(
        "Connecting to camera via RTSP: rtsp://%s:****@%s:%s%s",
        username,
        host,
        camera["port"],
        camera["path"]
    )

    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-loglevel", "error",
                "-rtsp_transport", "tcp",
                "-i", url,
                "-frames:v", "1",
                "-q:v", "2",
                "-f", "image2pipe",
                "-vcodec", "mjpeg",
                "pipe:1"
            ],
            capture_output=True,
            timeout=15
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Camera timeout")

    if result.returncode != 0 or not result.stdout:
        raise HTTPException(502, "Capture failed")

    return {
        "status": "success",
        "camera": request.camera,
        "mime_type": "image/jpeg",
        "encoding": "base64",
        "data": base64.b64encode(
            result.stdout
        ).decode("utf-8")
    }