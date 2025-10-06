from pydantic import BaseModel

class AddMemoryReq(BaseModel):
    content: str

class QueryReq(BaseModel):
    query: str
    top_k: int = 5
