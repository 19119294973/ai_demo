import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from LLM import generate_response

app = FastAPI()

@app.get("/")
async def stream():
    return StreamingResponse(
        generate_response(),
        media_type="text/plain; charset=utf-8"
    )

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)