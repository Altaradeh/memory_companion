from fastapi import FastAPI, HTTPException
import datetime
from backend.db import MemoryDB
from backend.openai_utils import summarize_text, get_embedding, classify_distress, client
import math, json
from backend.models import AddMemoryReq, QueryReq

app = FastAPI(title="Memory Companion API")
db = MemoryDB()

DISTRESS_WORDS = ["lost","confused","can't find","help"]  # legacy; may remove later

@app.post("/add_memory")
def add_memory(req: AddMemoryReq):
    summary = summarize_text(req.content)
    emb = get_embedding(req.content)
    mid = db.add_memory(req.content, summary, emb)
    # AI-based distress classification
    classification = classify_distress(req.content)
    if classification.get('is_distress'):
        db.add_alert(
            msg=req.content[:160],
            alert_type="ai_distress",
            severity=classification.get('severity', 0)
        )
    return {"id": mid, "summary": summary, "distress": classification}

def _cosine(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x*y for x,y in zip(a,b))
    na = math.sqrt(sum(x*x for x in a)) or 1e-9
    nb = math.sqrt(sum(y*y for y in b)) or 1e-9
    return dot / (na*nb)

@app.post("/query")
def query(req: QueryReq):
    q_emb = get_embedding(req.query)
    memories = db.list_memories(limit=200)
    # Extract embeddings from DB (stored as JSON); fallback if parse fails
    enriched = []
    import sqlite3, json as _json
    # Direct SQL to fetch embedding_json along with others
    c = db.conn.cursor()
    c.execute("SELECT id, timestamp, summary, content, embedding_json FROM memories ORDER BY timestamp DESC LIMIT 200")
    rows = c.fetchall()
    for r in rows:
        try:
            emb = _json.loads(r[4])
        except Exception:
            emb = []
        enriched.append({
            'id': r[0],
            'timestamp': r[1],
            'summary': r[2],
            'content': r[3],
            'embedding': emb,
        })
    for item in enriched:
        item['score'] = _cosine(q_emb, item['embedding'])
    enriched.sort(key=lambda x: x['score'], reverse=True)
    top = enriched[:req.top_k]

    # Build context for answer synthesis
    context_blocks = []
    for t in top:
        context_blocks.append(f"Memory (score {t['score']:.3f}) @ {t['timestamp']}: {t['content']}")
    context_text = "\n".join(context_blocks) or "(no relevant memories)"

    answer_prompt = (
        "You are a helpful memory companion. Given the user's stored personal memories and a question, "
        "answer with a concise factual sentence pulled strictly from the memories. If uncertain, say 'I am not sure based on what you told me.'\n\n" 
        f"Question: {req.query}\n\nMemories:\n{context_text}\n\nAnswer:" )

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"system","content":"You return one short helpful sentence."},{"role":"user","content": answer_prompt}],
        max_tokens=60,
        temperature=0
    )
    answer = completion.choices[0].message.content.strip()

    return {
        "answer": answer,
        "matches": [
            {"summary": m['summary'], "timestamp": m['timestamp'], "score": m['score']} for m in top
        ]
    }

@app.get("/alerts")
def alerts():
    return db.list_alerts()

@app.post("/alerts/{alert_id}/read")
def mark_alert_read(alert_id: str):
    ok = db.mark_alert_read(alert_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"status": "ok", "id": alert_id}

@app.delete("/alerts/{alert_id}")
def delete_alert(alert_id: str):
    ok = db.delete_alert(alert_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"status": "deleted", "id": alert_id}

@app.get("/daily_summary")
def daily_summary():
    today = datetime.datetime.utcnow().date().isoformat()  # YYYY-MM-DD
    todays = db.memories_for_date(today)
    if not todays:
        return {"date": today, "summary": None, "count": 0}
    # Concatenate original contents (not just summaries) for richer context, but limit size
    combined = "\n".join(m["content"] for m in todays)[:4000]
    prompt_block = (
        "Summarize the person's day in 3-5 short bullet points focusing on people met, activities, and any notable events. "
        "Be concise and supportive."
    )
    # Reuse summarize_text but with a custom call (could create new util; here we inline for simplicity)
    # We'll call summarize_text for each bullet attempt if needed; simple single summarization for now.
    summary = summarize_text(prompt_block + "\n\nDay Log:\n" + combined)
    return {"date": today, "summary": summary, "count": len(todays)}

@app.get("/memories")
def list_recent_memories(limit: int = 20):
    """Return the most recent memories (default 20)."""
    mems = db.list_memories(limit=limit)
    return {"memories": [
        {"id": m["id"], "timestamp": m["timestamp"], "summary": m["summary"], "content": m["content"]}
        for m in mems
    ]}
