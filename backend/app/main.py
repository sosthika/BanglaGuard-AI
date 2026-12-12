import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from .schemas import PredictRequest
from .database import init_db, save_prediction, get_history
from .ml.predictor import NewsPredictor, ModelNotReady

predictor = NewsPredictor()
WARNING = "Automated model estimate only, not a fact-check or proof. Verify claims with multiple reliable sources and consider context."

@asynccontextmanager
async def lifespan(app):
    init_db()
    yield

app = FastAPI(title="BanglaGuard AI API", version="1.0.0",
              description="Bangla/Banglish/English news-like text classification. Not factual verification.",
              lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[os.getenv("FRONTEND_ORIGIN","http://localhost:5173")],
                   allow_credentials=False, allow_methods=["GET","POST"], allow_headers=["*"])

@app.get("/")
def root(): return {"message":"BanglaGuard AI API","docs":"/docs"}

@app.get("/health")
def health(): return {"status":"ok","model_ready":predictor.ready,"model_type":predictor.kind}

@app.get("/api/metrics")
def metrics():
    import json
    path = os.path.join(os.path.dirname(__file__),"artifacts","evaluation.json")
    if not os.path.exists(path): return {"available":False,"message":"No evaluation report. Train and evaluate using a reviewed dataset."}
    with open(path,encoding="utf-8") as f: return {"available":True,"report":json.load(f)}

def run_prediction(text):
    if not text.strip(): raise HTTPException(422,"Text is empty.")
    try: label, confidence, probabilities, model_name = predictor.predict(text)
    except ModelNotReady as exc: raise HTTPException(503,{"code":"model_not_trained","message":str(exc)})
    save_prediction(text,label,confidence,model_name)
    return {"label":label,"confidence":round(confidence,4),
            "probabilities":{k:round(v,4) for k,v in probabilities.items()},
            "warning":WARNING,"model":model_name}

@app.post("/api/predict")
def predict(request: PredictRequest): return run_prediction(request.text)

@app.post("/api/ocr-predict")
async def ocr_predict(file: UploadFile = File(...)):
    if file.content_type not in ("image/png","image/jpeg","image/webp"):
        raise HTTPException(415,"Upload PNG, JPEG or WEBP.")
    content = await file.read()
    if len(content) > int(os.getenv("MAX_UPLOAD_MB","8"))*1024*1024:
        raise HTTPException(413,"Image exceeds upload limit.")
    try:
        from .services.ocr import extract_text
        extracted = extract_text(content)
    except Exception as exc: raise HTTPException(500,f"OCR failed: {type(exc).__name__}")
    if len(extracted.strip()) < 5: raise HTTPException(422,"OCR could not extract enough text.")
    result = run_prediction(extracted)
    result["extracted_text"] = extracted
    return result

@app.get("/api/history")
def history(): return {"items":get_history()}
