import os
from pathlib import Path

import gradio as gr
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from google import genai
from google.genai import types

client = genai.Client()

# Keep Google's downloaded verification HTML file in the same folder as app.py.
VERIFY_FILENAME = "google4411919e2e1b2fae.html"
VERIFY_FILE = Path(__file__).resolve().parent / VERIFY_FILENAME


def respond(message, history):
    contents = []
    for turn in history:
        role = "model" if turn["role"] == "assistant" else "user"
        text = (
            turn["content"]
            if isinstance(turn["content"], str)
            else turn["content"][0]["text"]
        )
        contents.append(
            types.Content(role=role, parts=[types.Part.from_text(text=text)])
        )

    contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=message)])
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction="You are sansGPT, a helpful personal AI assistant."
        ),
    )
    return response.text


demo = gr.ChatInterface(
    fn=respond,
    title="sansGPT",
    description="Your personal AI assistant powered by Gemini.",
)

# Add the Google verification endpoint before mounting Gradio.
app = FastAPI()


@app.get("/" + VERIFY_FILENAME)
def google_site_verification():
    if not VERIFY_FILE.is_file():
        return JSONResponse(
            status_code=404,
            content={"detail": f"{VERIFY_FILENAME} is not present beside app.py"},
        )
    return FileResponse(VERIFY_FILE, media_type="text/html")


# Serve the Gradio chatbot at the website root.
app = gr.mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 7860)),
    )
