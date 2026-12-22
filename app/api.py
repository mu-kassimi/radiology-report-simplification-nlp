import os
from fastapi import UploadFile, File, Form
from app.pipeline import extract_text_from_pdf, extract_text_from_image
from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.pipeline import RadiologySimplificationPipeline

MODEL_DIR = os.getenv("MODEL_DIR", "artifacts/BART_base_lr_5e_5")
app = FastAPI(
    title="BioLaySumm Radiology Simplifier API",
    description="API de vulgarisation de comptes rendus de radiologie (BART-base affiné + contrôles cliniques).",
    version="1.0.0",
)

pipeline = RadiologySimplificationPipeline(model_dir=MODEL_DIR)


class SimplifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000, description="Compte rendu de radiologie technique")
    block_trigrams: bool = Field(True, description="Activer no_repeat_ngram_size=3 pour éviter les répétitions")


class BatchSimplifyRequest(BaseModel):
    reports: List[str] = Field(..., min_length=1, max_length=32)
    block_trigrams: bool = True


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": True,
        "device": pipeline.device,
        "base_model": pipeline.cfg.get("base_model", "facebook/bart-base"),
    }


@app.post("/simplify")
def simplify_report(req: SimplifyRequest):
    try:
        return pipeline.simplify(req.text, block_trigrams=req.block_trigrams)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur interne d'inférence : {e}")


@app.post("/simplify/batch")
def simplify_batch(req: BatchSimplifyRequest):
    results = []
    for idx, text in enumerate(req.reports):
        try:
            results.append({"index": idx, "status": "ok", "data": pipeline.simplify(text, req.block_trigrams)})
        except ValueError as e:
            results.append({"index": idx, "status": "error", "detail": str(e)})
    return {"count": len(results), "results": results}

@app.post("/simplify/file")
async def simplify_file(
    file: UploadFile = File(...),
    block_trigrams: bool = Form(True),
):
    filename = (file.filename or "").lower()
    content = await file.read()

    try:
        if filename.endswith(".pdf"):
            extracted_text = extract_text_from_pdf(content)
        elif filename.endswith((".png", ".jpg", ".jpeg", ".webp")):
            extracted_text = extract_text_from_image(content)
        else:
            raise HTTPException(status_code=400, detail="Format non supporté. Utilisez PDF, PNG ou JPG.")

        result = pipeline.simplify(extracted_text, block_trigrams=block_trigrams)
        result["filename"] = file.filename
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors du traitement du fichier : {e}")