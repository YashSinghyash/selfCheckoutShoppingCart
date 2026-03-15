from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import os
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from fastapi.staticfiles import StaticFiles
from collections import Counter
from datetime import datetime
import io
import tempfile
try:
    from fpdf import FPDF
except ImportError:  # Optional dependency
    FPDF = None


app = FastAPI()
app.mount("/frontend", StaticFiles(directory="../frontend"), name="frontend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent / "smartCartFolder"
BILL_PATH = BASE_DIR / "bill.txt"
MODEL_PATH = BASE_DIR / "yolov8n.pt"
PRODUCTS_PATH = BASE_DIR / "products.json"
INVENTORY_PATH = BASE_DIR / "inventory.json"


# Bill and inventory logic
import json
def load_catalog():
    default_catalog = {
        "bottle": {"price": 120098},
        "cell phone": {"price": 30000},
    }
    if PRODUCTS_PATH.exists():
        try:
            raw = PRODUCTS_PATH.read_text(encoding="utf-8")
            data = json.loads(raw) if raw.strip() else {}
            if isinstance(data, dict) and data:
                return data
        except Exception as exc:
            print(f"Could not read products.json: {exc}\nFalling back to defaults.")
    return default_catalog

PRODUCT_CATALOG = load_catalog()
ALLOWED_LABELS = set(PRODUCT_CATALOG.keys())
model = None  # Lazy-load for stability with reload
bill = {}  # {label: {"price": int, "qty": int}}
inventory = {}  # persisted sold counts


def load_inventory():
    if INVENTORY_PATH.exists():
        try:
            data = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception as exc:
            print(f"Could not read inventory.json: {exc}\nStarting with empty inventory.")
    return {}


def save_inventory():
    try:
        INVENTORY_PATH.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"Failed to write inventory.json: {exc}")

def get_model():
    global model
    if model is None:
        model = YOLO(str(MODEL_PATH))
    return model


# Initialize persisted state
inventory = load_inventory()
if not BILL_PATH.exists():
    BILL_PATH.touch()

def write_bill():
    with open(BILL_PATH, "w", encoding="utf-8") as f:
        f.write("SMART CART BILL\n")
        f.write("-------------------------\n")
        total = 0
        for item, data in bill.items():
            line_total = data["qty"] * data["price"]
            total += line_total
            f.write(f"{item:12} {data['qty']} x Rs {data['price']} = Rs {line_total}\n")
        f.write("-------------------------\n")
        f.write(f"TOTAL = Rs {total}\n")

def timestamp_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def reset_bill():
    bill.clear()
    write_bill()

@app.post("/detect")
def detect(file: UploadFile = File(...)):
    try:
        print("/detect endpoint called")
        contents = file.file.read()
        print(f"Received file size: {len(contents)} bytes")
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            print("Failed to decode image")
            return JSONResponse(content={"error": "Failed to decode image"}, status_code=400)
        print(f"Image shape: {img.shape}")
        mdl = get_model()
        results = mdl(img, conf=0.4, verbose=False)

        detected = []
        for r in results:
            for box in r.boxes:
                label = mdl.names[int(box.cls[0])]
                if label in ALLOWED_LABELS:
                    detected.append(label)

        counts = Counter(detected)
        updated = False
        for label, count in counts.items():
            price = PRODUCT_CATALOG[label]["price"]
            qty = bill.get(label, {}).get("qty", 0) + count
            bill[label] = {"price": price, "qty": qty}
            updated = True

        if updated:
            write_bill()
            print("Bill updated.")
        print(f"Detected: {detected}")
        return {"detected": detected}
    except Exception as e:
        print(f"Detection error: {e}")
        # Reset model on corruption so next call will reload clean
        global model
        model = None
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/bill/reset")
def reset_bill_endpoint():
    try:
        reset_bill()
        return {"status": "reset"}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.get("/bill")
def get_bill():
    try:
        with open(BILL_PATH, 'r') as f:
            bill_content = f.read()
        return JSONResponse(content={"bill": bill_content})
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.get("/inventory")
def get_inventory():
    try:
        items = []
        total_value = 0
        for name, data in inventory.items():
            line_total = data["qty"] * data["price"]
            total_value += line_total
            items.append({"name": name, "qty": data["qty"], "price": data["price"], "line_total": line_total})
        return {"items": items, "total_value": total_value, "updated_at": timestamp_str()}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.post("/bill/commit")
def commit_bill_to_inventory():
    try:
        if not bill:
            return {"status": "no-items", "message": "Bill is empty"}
        # Merge bill items into persisted inventory counts
        for name, data in bill.items():
            current = inventory.get(name, {"qty": 0, "price": data["price"]})
            # Keep the latest price seen
            merged_qty = current.get("qty", 0) + data["qty"]
            inventory[name] = {"qty": merged_qty, "price": data["price"]}
        save_inventory()
        return {"status": "committed", "items": inventory}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.get("/bill/pdf")
def get_bill_pdf():
    if FPDF is None:
        return JSONResponse(content={"error": "fpdf not installed. Install with 'pip install fpdf2'"}, status_code=500)
    try:
        with open(BILL_PATH, 'r') as f:
            bill_text = f.read()
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

    # Force ASCII text (replace any remaining ₹ or non-Latin chars) to satisfy core PDF fonts
    sanitized = bill_text.replace("₹", "Rs ")
    safe_text = sanitized.encode("ascii", errors="ignore").decode("ascii")
    # If we dropped characters, also refresh the bill file so future reads are clean
    if safe_text != bill_text:
        try:
            BILL_PATH.write_text(safe_text, encoding="utf-8")
        except Exception:
            pass

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=14)
    pdf.cell(0, 10, "COPRE", ln=1, align="C")
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 8, f"Generated: {timestamp_str()}", ln=1, align="C")
    pdf.ln(4)
    pdf.set_font("Courier", size=11)
    for line in safe_text.splitlines():
        pdf.cell(0, 7, line, ln=1)

    try:
        # Prefer in-memory output; handle both str and bytes/bytearray
        raw_pdf = pdf.output(dest='S')
        pdf_bytes = raw_pdf.encode('latin-1') if isinstance(raw_pdf, str) else bytes(raw_pdf)
    except Exception as exc:
        print(f"fpdf in-memory output failed: {exc}; falling back to temp file")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            pdf.output(tmp.name)
            tmp_path = Path(tmp.name)
        try:
            pdf_bytes = tmp_path.read_bytes()
        finally:
            try:
                tmp_path.unlink()
            except Exception:
                pass

    filename = f"bill_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    return StreamingResponse(io.BytesIO(pdf_bytes), media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename={filename}"})
