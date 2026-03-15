import json
import time
from pathlib import Path
import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
BILL_FILE = BASE_DIR / "bill.txt"
PRODUCTS_FILE = BASE_DIR / "products.json"
LOG_COOLDOWN = 6


def load_catalog() -> dict:
    """Load product catalog from products.json with a safe fallback."""
    default_catalog = {
        "bottle": {"price": 120098},
        "cell phone" : {"price" : 30000},
    }

    if PRODUCTS_FILE.exists():
        try:
            raw = PRODUCTS_FILE.read_text(encoding="utf-8")
            data = json.loads(raw) if raw.strip() else {}
            if isinstance(data, dict) and data:
                return data
            print("products.json is empty or invalid; using default catalog.")
        except Exception as exc:  
            print(f"Could not read products.json: {exc}\nFalling back to defaults.")

    return default_catalog


PRODUCT_CATALOG = load_catalog()
model = YOLO("yolov8n.pt")
bill: dict[str, dict[str, int]] = {}
last_logged_time: dict[str, float] = {}


def write_bill() -> None:
    with open(BILL_FILE, "w", encoding="utf-8") as f:
        f.write("SMART CART BILL\n")
        f.write("-------------------------\n")

        total = 0
        for item, data in bill.items():
            line_total = data["qty"] * data["price"]
            total += line_total
            f.write(f"{item:12} {data['qty']} x ₹{data['price']} = ₹{line_total}\n")

        f.write("-------------------------\n")
        f.write(f"TOTAL = ₹{total}\n")


def draw_detection(frame, box, label: str) -> None:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, label, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


def handle_detection(label: str) -> None:
    now = time.time()
    if label not in last_logged_time or now - last_logged_time[label] > LOG_COOLDOWN:
        last_logged_time[label] = now

        price = PRODUCT_CATALOG[label]["price"]
        qty = bill.get(label, {}).get("qty", 0) + 1
        bill[label] = {"price": price, "qty": qty}

        write_bill()
        print(f"Added: {label}")


def process_stream() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame capture failed; exiting.")
                break

            results = model(frame, conf=0.6, verbose=False)

            for r in results:
                for box in r.boxes:
                    label = model.names[int(box.cls[0])]
                    draw_detection(frame, box, label)

                    if label in PRODUCT_CATALOG:
                        handle_detection(label)

            cv2.imshow("Smart Cart", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    process_stream()
