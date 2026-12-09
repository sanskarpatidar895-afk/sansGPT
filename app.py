import os
import gradio as gr
from google import genai
from google.genai import types

client = genai.Client()

def respond(message, history):
    contents = []
    for turn in history:
        role = "model" if turn["role"] == "assistant" else "user"
        text = turn["content"] if isinstance(turn["content"], str) else turn["content"][0]["text"]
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

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
