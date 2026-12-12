import os
from pathlib import Path

import gradio as gr
from fastapi import FastAPI
from fastapi.responses import FileResponse, PlainTextResponse, Response
from google import genai
from google.genai import types

client = genai.Client()

BASE_DIR = Path(__file__).resolve().parent
VERIFY_FILENAME = "google4411919e2e1b2fae.html"
VERIFY_FILE = BASE_DIR / VERIFY_FILENAME
SITE_URL = "https://sansgpt.onrender.com"

SITEMAP_XML = f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>{SITE_URL}/</loc></url>
</urlset>
"""

ROBOTS_TXT = f"""User-agent: *
Allow: /

Sitemap: {SITE_URL}/sitemap.xml
"""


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


SEO_HEAD = """
<meta name="description" content="Meet sansGPT, your personal AI assistant powered by Gemini. Ask questions, get help, and explore ideas.">
<meta name="robots" content="index, follow">
<meta property="og:title" content="sansGPT - Your Personal AI Assistant">
<meta property="og:description" content="Your personal AI assistant powered by Gemini.">
<meta property="og:type" content="website">
<meta property="og:url" content="https://sansgpt.onrender.com/">
"""

with gr.Blocks(
    title="sansGPT - Your Personal AI Assistant",
    head=SEO_HEAD,
) as demo:
    gr.ChatInterface(
        fn=respond,
        title="sansGPT",
        description="Your personal AI assistant powered by Gemini.",
    )

app = FastAPI()


@app.get("/" + VERIFY_FILENAME)
def google_site_verification():
    if not VERIFY_FILE.is_file():
        return PlainTextResponse(
            f"Verification file missing: {VERIFY_FILENAME}",
            status_code=404,
        )
    return FileResponse(VERIFY_FILE, media_type="text/html")


@app.get("/sitemap.xml")
def sitemap():
    return Response(content=SITEMAP_XML, media_type="application/xml")


@app.get("/robots.txt")
def robots():
    return PlainTextResponse(ROBOTS_TXT, media_type="text/plain")


app = gr.mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 7860)),
    )
