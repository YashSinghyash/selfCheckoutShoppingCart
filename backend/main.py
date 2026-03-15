from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os

app = FastAPI()

# Allow CORS for local frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BILL_PATH = os.path.join(os.path.dirname(__file__), '../smartCartFolder/bill.txt')

@app.get("/bill")
def get_bill():
    try:
        with open(BILL_PATH, 'r') as f:
            bill_content = f.read()
        return JSONResponse(content={"bill": bill_content})
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
