import os
import asyncio
import time
import uuid
import json
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model config ─────────────────────────────────────────────────────────────

MODEL_CONFIG = {
    "chatgpt": {
        "url": "https://chatgpt.com",
        "prompt_selector": "#prompt-textarea",
        "send_selector": "button[data-testid='send-button']",
        "stop_selector": "button[data-testid='stop-button']",
        "response_selector": "[data-message-author-role='assistant']",
        "profile_dir": os.path.expanduser("~/.ai-router-profiles/chatgpt"),
    },
    "grok": {
        "url": "https://x.com/i/grok",
        "prompt_selector": "textarea[placeholder]",
        "send_selector": "button[aria-label='Send']",
        "stop_selector": "button[aria-label='Stop']",
        "response_selector": "[data-testid='bot-turn']",
        "profile_dir": os.path.expanduser("~/.ai-router-profiles/grok"),
    },
    "gemini": {
        "url": "https://gemini.google.com",
        "prompt_selector": "rich-textarea .ql-editor",
        "send_selector": "button.send-button",
        "stop_selector": "button.stop-button",
        "response_selector": "model-response",
        "profile_dir": os.path.expanduser("~/.ai-router-profiles/gemini"),
    },
}

ALIASES = {
    "gpt-4": "chatgpt", "gpt-4o": "chatgpt", "gpt-3.5-turbo": "chatgpt",
    "chatgpt": "chatgpt",
    "grok": "grok", "grok-2": "grok",
    "gemini": "gemini", "gemini-pro": "gemini", "gemini-1.5-pro": "gemini",
}

# ── Driver pool ───────────────────────────────────────────────────────────────

drivers: dict = {}


def resolve_model(name: str) -> str:
    return ALIASES.get(name.lower(), "chatgpt")


def get_driver(model: str):
    if model not in drivers:
        cfg = MODEL_CONFIG[model]
        os.makedirs(cfg["profile_dir"], exist_ok=True)

        # Remove stale SingletonLock
        lock = os.path.join(cfg["profile_dir"], "SingletonLock")
        if os.path.exists(lock):
            os.remove(lock)

        options = uc.ChromeOptions()
        chrome_bin = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        if os.path.exists(chrome_bin):
            options.binary_location = chrome_bin
        options.add_argument("--window-size=1280,800")
        options.add_argument("--window-position=9999,9999")  # move off-screen
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-gpu")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-blink-features=AutomationControlled")
        options.add_argument(f"--user-data-dir={cfg['profile_dir']}")

        driver = uc.Chrome(options=options, use_subprocess=True)
        driver.get(cfg["url"])
        print(f"==> [{model}] Browser opened. Please LOGIN if needed.")
        print(f"==> [{model}] Waiting up to 120s for prompt textarea...")

        try:
            WebDriverWait(driver, 120).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, cfg["prompt_selector"]))
            )
            print(f"==> [{model}] Ready.")
        except Exception:
            print(f"==> [{model}] Timeout waiting for prompt. Continuing anyway.")

        drivers[model] = driver

    return drivers[model]


def send_prompt_and_stream(model: str, prompt: str):
    cfg = MODEL_CONFIG[model]
    d = get_driver(model)

    # Input prompt
    textarea = WebDriverWait(d, 30).until(
        EC.element_to_be_clickable((By.CSS_SELECTOR, cfg["prompt_selector"]))
    )
    textarea.click()
    d.execute_script("arguments[0].innerText = arguments[1];", textarea, prompt)
    time.sleep(0.3)

    # Dispatch input event so UI registers the text
    d.execute_script(
        "arguments[0].dispatchEvent(new Event('input', {bubbles: true}));",
        textarea
    )
    time.sleep(0.3)

    # Click send
    send_btn = WebDriverWait(d, 10).until(
        EC.element_to_be_clickable((By.CSS_SELECTOR, cfg["send_selector"]))
    )
    send_btn.click()
    time.sleep(2)

    # Stream response
    last_text = ""
    stable_count = 0

    while True:
        try:
            messages = d.find_elements(By.CSS_SELECTOR, cfg["response_selector"])
            if not messages:
                time.sleep(0.5)
                continue

            current_text = messages[-1].text

            if current_text != last_text:
                delta = current_text[len(last_text):]
                last_text = current_text
                stable_count = 0
                yield delta
            else:
                stable_count += 1
                if stable_count >= 8:
                    stop_btns = d.find_elements(By.CSS_SELECTOR, cfg["stop_selector"])
                    if not stop_btns:
                        break
                    stable_count = 0

            time.sleep(0.4)

        except Exception as e:
            print(f"[{model}] Stream error: {e}")
            break


# ── OpenAI-compatible endpoints ───────────────────────────────────────────────

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    stream = body.get("stream", False)
    model_name = body.get("model", "chatgpt")
    model = resolve_model(model_name)

    if model not in MODEL_CONFIG:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model_name}")

    prompt = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    if not prompt:
        raise HTTPException(status_code=400, detail="No user message found")

    req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    if stream:
        chunk_queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_event_loop()

        def producer():
            try:
                for chunk in send_prompt_and_stream(model, prompt):
                    loop.call_soon_threadsafe(chunk_queue.put_nowait, chunk)
            finally:
                loop.call_soon_threadsafe(chunk_queue.put_nowait, None)

        loop.run_in_executor(None, producer)

        async def event_stream():
            while True:
                chunk = await chunk_queue.get()
                if chunk is None:
                    break
                data = {
                    "id": req_id, "object": "chat.completion.chunk",
                    "created": created, "model": model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": chunk}, "finish_reason": None}]
                }
                yield f"data: {json.dumps(data)}\n\n"
            yield f"data: {json.dumps({'id': req_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    else:
        loop = asyncio.get_event_loop()
        full_text = await loop.run_in_executor(None, lambda: "".join(send_prompt_and_stream(model, prompt)))
        return JSONResponse({
            "id": req_id, "object": "chat.completion", "created": created, "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": full_text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        })


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": "chatgpt", "object": "model", "created": 0, "owned_by": "selenium"},
            {"id": "grok", "object": "model", "created": 0, "owned_by": "selenium"},
            {"id": "gemini", "object": "model", "created": 0, "owned_by": "selenium"},
        ]
    }


@app.get("/health")
async def health():
    return {"status": "ok", "active_sessions": list(drivers.keys())}


@app.post("/v1/sessions/{model}/show")
async def show_browser(model: str):
    """Move browser window back on-screen (for manual login)."""
    model = resolve_model(model)
    if model not in drivers:
        raise HTTPException(status_code=404, detail="No session for this model")
    drivers[model].execute_script("window.moveTo(100, 100); window.resizeTo(1280, 800);")
    return {"status": "shown"}


@app.post("/v1/sessions/{model}/hide")
async def hide_browser(model: str):
    """Move browser window off-screen."""
    model = resolve_model(model)
    if model not in drivers:
        raise HTTPException(status_code=404, detail="No session for this model")
    drivers[model].execute_script("window.moveTo(9999, 9999);")
    return {"status": "hidden"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
