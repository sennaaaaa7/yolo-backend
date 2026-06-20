from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from PIL import Image
import io
import numpy as np

app = FastAPI(title="YOLO Deteksi 3 Objek API")

# Izinkan request dari domain manapun (supaya frontend di Vercel bisa akses)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model sekali saat server start
model = YOLO("best.pt")

@app.get("/")
def root():
    return {"status": "API aktif", "message": "YOLO Deteksi 3 Objek - Machine Vision"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Baca gambar yang dikirim dari frontend
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_np = np.array(image)

    # Jalankan deteksi
    results = model.predict(source=image_np, conf=0.4, verbose=False)

    # Susun hasil deteksi jadi format JSON sederhana
    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        conf = float(box.conf[0])
        xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]

        detections.append({
            "class": cls_name,
            "confidence": round(conf, 3),
            "box": {
                "x1": round(xyxy[0], 1),
                "y1": round(xyxy[1], 1),
                "x2": round(xyxy[2], 1),
                "y2": round(xyxy[3], 1),
            }
        })

    return JSONResponse(content={"detections": detections})
