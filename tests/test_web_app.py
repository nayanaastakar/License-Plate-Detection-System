import sys
from pathlib import Path
import pytest

base_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(base_dir))
from web_app import app

@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client

def test_index_route(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"License Plate Detection" in response.data

def test_api_process_default_image(client):
    response = client.post("/api/process", data={"use_default_image": "true", "min_area": 120})
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "success"
    assert data["count"] >= 1
    assert data["detections"][0]["plate_text"] == "MH20EE7602"
    assert "final_number_plate.jpg" in data["detections"][0]["crop_file"]

def test_api_process_default_video(client):
    response = client.post("/api/process", data={"use_default": "true", "min_area": 120})
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "success"
    assert data["count"] >= 1
    assert data["detections"][0]["frame"] >= 1
    assert "crop_file" in data["detections"][0]

def test_api_process_upload_file(client):
    img_path = base_dir / "img car.jpg"
    with open(img_path, "rb") as f:
        response = client.post("/api/process", data={
            "file": (f, "test_car.jpg"),
            "min_area": 120
        }, content_type="multipart/form-data")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "success"
    assert data["count"] >= 1
    assert data["detections"][0]["plate_text"] == "MH20EE7602"

def test_api_camera_latest(client):
    response = client.get("/api/camera/latest")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "success"

def test_invalid_file_type(client):
    from io import BytesIO
    response = client.post("/api/process", data={
        "file": (BytesIO(b"fake text"), "fake.txt"),
    }, content_type="multipart/form-data")
    assert response.status_code == 400
