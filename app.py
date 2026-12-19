"""Traffic Mitra 2.0 FastAPI application."""
from __future__ import annotations
import logging, os, re, shutil
from functools import lru_cache
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from config import DATA_DIR, UPLOAD_DIR, VECTOR_STORE_DIR, EMBEDDING_MODEL_NAME, GEMINI_MODEL, MIN_RELEVANCE_SCORE, TEMPORARY_LOCAL_MODE, TOP_K, MAX_UPLOAD_MB
import database
from rag_pipeline import (GeminiConfigurationError, GeminiGenerationError, KnowledgeBaseError,
    format_local_answer, generate_grounded_answer, get_embedding_model,
    load_or_build_index, retrieve_relevant_chunks)

logging.basicConfig(level=logging.INFO)
logger=logging.getLogger(__name__)
ROOT=Path(__file__).resolve().parent
ROAD_SCOPE=re.compile(r"\b(traffic|road|driv\w*|accident|crash|collision|helmet|seat[\s-]?belt|pedestrian|crossing|signal|sign|speed|tailgat\w*|two[\s-]?wheeler|motorcycl\w*|scooter|bicycle|cyclist|highway|intersection|lane|overtak\w*|brak\w*|visibility|blind spot|child seat|rain|fog|tyre|tire|vehicle safety)\b",re.I)
OUT_OF_SCOPE="I'm Traffic Mitra, a road-safety learning assistant. Please ask a question related to road use, traffic awareness or safer travel."
app=FastAPI(title="Traffic Mitra 2.0",version="2.0.0",description="Educational road-safety learning and RAG assistant.")

class QuestionRequest(BaseModel):
    question:str=Field(min_length=1,max_length=2000)
class QuizSubmission(BaseModel):
    answers:dict[str,int]
class ChecklistUpdate(BaseModel):
    completed:bool
class ObservationRequest(BaseModel):
    category:str=Field(min_length=2,max_length=60)
    severity:str=Field(pattern="^(low|medium|high)$")
    area:str=Field(default="",max_length=100)
    description:str=Field(min_length=8,max_length=800)

QUIZ=[
 {"id":"q1","question":"What is the safest response when visibility becomes poor in fog?","options":["Increase speed to leave the fog quickly","Reduce speed and stop at a safe place if continuing is unsafe","Use high beams continuously","Follow the vehicle ahead very closely"],"correct":1,"explanation":"Reduce speed, use appropriate lighting and leave the roadway at a safe place if you cannot continue safely."},
 {"id":"q2","question":"Why should a following gap be increased in rain?","options":["Tyres always grip better in rain","Stopping needs can increase on wet surfaces","It saves fuel in every case","It improves mobile reception"],"correct":1,"explanation":"Wet or slippery conditions can increase stopping needs; allow more space."},
 {"id":"q3","question":"What should a driver do before turning across a cycle lane?","options":["Check mirrors and blind spots","Rely only on the indicator","Accelerate without checking","Sound the horn continuously"],"correct":0,"explanation":"Check mirrors and blind spots and make the manoeuvre only when safe and lawful."},
 {"id":"q4","question":"What is the correct approach to a phone while driving?","options":["Read messages at red lights","Hold it below the dashboard","Set navigation before moving and pull over safely before using it","Use it only on busy roads"],"correct":2,"explanation":"Avoid handling or looking at a phone while driving. Pull over in a safe, lawful place first."},
 {"id":"q5","question":"Does a green signal guarantee that an intersection is clear?","options":["Yes, always","No; check that pedestrians and traffic have cleared","Only at night","Only for two-wheelers"],"correct":1,"explanation":"A green indication does not make it safe to proceed if others are still clearing the junction."},
 {"id":"q6","question":"What should you do if you witness a crash?","options":["Enter the road immediately","Move injured people in every case","Protect yourself, avoid creating another hazard and contact local emergency services","Share unverified details online"],"correct":2,"explanation":"Protect yourself first, avoid additional hazards and contact the appropriate local emergency service."},
 {"id":"q7","question":"What is a helmet's intended protection dependent on?","options":["Colour","Correct fit and secure fastening","Brand logo size","Riding speed only"],"correct":1,"explanation":"A properly fitted and securely fastened helmet is important for intended protection."},
 {"id":"q8","question":"What does a road-safety guide's general advice replace?","options":["Current local rules","The vehicle owner's manual","Neither official guidance nor professional advice","Both"],"correct":2,"explanation":"Educational material does not replace current official guidance or professional advice."}
]
@app.on_event("startup")
def startup():
    database.init_db()
    UPLOAD_DIR.mkdir(parents=True,exist_ok=True)
    VECTOR_STORE_DIR.mkdir(parents=True,exist_ok=True)

@lru_cache(maxsize=1)
def resources():
    model=get_embedding_model(EMBEDDING_MODEL_NAME)
    bundle=load_or_build_index(DATA_DIR,VECTOR_STORE_DIR/"traffic_safety.faiss",
        VECTOR_STORE_DIR/"traffic_safety.metadata.json",model,EMBEDDING_MODEL_NAME)
    return bundle,model

@app.get("/api/health")
def health():
    return {"status":"ok","app":"Traffic Mitra 2.0",
            "mode":"temporary_local" if TEMPORARY_LOCAL_MODE else "gemini",
            "gemini_configured":bool(os.getenv("GOOGLE_API_KEY"))}

@app.get("/api/dashboard")
def get_dashboard():
    return database.dashboard()

@app.post("/api/ask")
def ask_question(request:QuestionRequest)->dict[str,Any]:
    question=request.question.strip()
    if not question: raise HTTPException(422,"Enter a question first.")
    if not ROAD_SCOPE.search(question): return {"answer":OUT_OF_SCOPE,"sources":[]}
    if not os.getenv("GOOGLE_API_KEY"): raise HTTPException(503,"Configure GOOGLE_API_KEY in .env.")
    try:
        bundle,model=resources()
        sources=retrieve_relevant_chunks(question,bundle,model,TOP_K,MIN_RELEVANCE_SCORE)
        if not sources:
            answer="I could not find sufficiently relevant evidence in the local road-safety documents. Please consult current official guidance."
        elif TEMPORARY_LOCAL_MODE:
            answer=format_local_answer(sources)
        else:
            try: answer=generate_grounded_answer(question,sources,model_name=GEMINI_MODEL)
            except GeminiGenerationError:
                logger.exception("Generation failed; returning retrieved excerpts.")
                answer=format_local_answer(sources)
    except (GeminiConfigurationError,KnowledgeBaseError) as exc:
        raise HTTPException(503,str(exc)) from exc
    except Exception as exc:
        logger.exception("RAG request failed")
        raise HTTPException(502,"Unable to prepare a grounded answer. Please try again.") from exc
    return {"answer":answer,"sources":[{"text":s.text,"source":s.source,"page":s.page,"score":s.score} for s in sources]}

@app.get("/api/quiz")
def get_quiz():
    return {"questions":[{"id":q["id"],"question":q["question"],"options":q["options"]} for q in QUIZ]}
@app.post("/api/quiz/submit")
def submit_quiz(payload:QuizSubmission):
    score=0; review=[]
    for q in QUIZ:
        selected=payload.answers.get(q["id"],-1)
        correct=selected==q["correct"]
        score+=int(correct)
        review.append({"id":q["id"],"correct":correct,"correct_index":q["correct"],"explanation":q["explanation"]})
    database.add_attempt(score,len(QUIZ))
    return {"score":score,"total":len(QUIZ),"percentage":round(score/len(QUIZ)*100),"review":review}
@app.get("/api/quiz/history")
def quiz_history(): return {"attempts":database.get_attempts()}

@app.get("/api/checklist")
def checklist(): return {"items":database.get_checklist()}
@app.patch("/api/checklist/{item_key}")
def update_checklist(item_key:str,payload:ChecklistUpdate):
    if not database.set_checklist(item_key,payload.completed):
        raise HTTPException(404,"Checklist item not found.")
    return {"status":"updated","item_key":item_key,"completed":payload.completed}

@app.get("/api/observations")
def observations(): return {"items":database.get_observations()}
@app.post("/api/observations")
def create_observation(payload:ObservationRequest):
    record_id=database.add_observation(payload.category,payload.severity,payload.area.strip(),payload.description.strip())
    return {"id":record_id,"status":"saved","note":"Saved locally only; this does not notify authorities or verify the observation."}
@app.delete("/api/observations/{record_id}")
def remove_observation(record_id:int):
    if not database.delete_observation(record_id): raise HTTPException(404,"Observation not found.")
    return {"status":"deleted"}

@app.post("/api/upload")
async def upload_document(file:UploadFile=File(...)):
    suffix=Path(file.filename or "").suffix.lower()
    if suffix not in {".pdf",".md"}: raise HTTPException(415,"Only PDF and Markdown files are supported.")
    content=await file.read()
    if len(content)>MAX_UPLOAD_MB*1024*1024: raise HTTPException(413,f"File exceeds {MAX_UPLOAD_MB} MB.")
    if not content: raise HTTPException(400,"The uploaded file is empty.")
    safe_name=re.sub(r"[^A-Za-z0-9._-]","_",Path(file.filename).name)
    target=UPLOAD_DIR/safe_name
    if target.exists(): raise HTTPException(409,"A file with this name already exists.")
    target.write_bytes(content)
    resources.cache_clear()
    return {"status":"uploaded","filename":safe_name,"message":"Document saved. Rebuild or refresh the knowledge index before asking questions about it."}
@app.post("/api/reindex")
def reindex():
    resources.cache_clear()
    if not os.getenv("GOOGLE_API_KEY"): raise HTTPException(503,"Configure GOOGLE_API_KEY before indexing.")
    try:
        bundle,model=resources()
        return {"status":"indexed","chunks":len(bundle.chunks),"fingerprint":bundle.fingerprint[:12]}
    except Exception as exc: raise HTTPException(503,"Could not rebuild the knowledge index.") from exc

@app.get("/{asset_path:path}",include_in_schema=False)
def frontend(asset_path:str=""):
    if asset_path not in {"","index.html"}: raise HTTPException(404,"Not found")
    return FileResponse(ROOT/"public"/"index.html")
