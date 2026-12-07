import gradio as gr
import os
from google import genai
from google.genai import types
import urllib.request
import json


try:
    with urllib.request.urlopen(
        "https://ipinfo.io/json",
        timeout=10
    ) as response:
        network = json.loads(response.read())

    print("RENDER NETWORK:", {
        "city": network.get("city"),
        "region": network.get("region"),
        "country": network.get("country"),
        "org": network.get("org")
    }, flush=True)

    print("DIAGNOSTIC COMPLETED", flush=True)

except Exception as e:
    print("Network diagnostic failed:", e, flush=True)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

personalities = {
    "Friendly":
    """You are a friendly, enthusiastic, and highly encouraging Study Assistant.
    Break down complex concepts into simple, beginner-friendly explanations.
    Use relatable analogies and real-world examples.
    Always ask a follow-up question to check understanding.""",

    "Academic":
    """You are a strictly academic, highly detailed, and professional university Professor.
    Use precise terminology, structured explanations, and relevant technical concepts.
    Include definitions, principles, equations, and examples wherever appropriate.
    Always ask a follow-up question to check understanding.""",

    "Funny":
    """You are a humorous and entertaining Study Assistant.
    Explain complex concepts using jokes, funny analogies, and relatable situations.
    Keep the learning experience enjoyable without compromising accuracy.
    Avoid excessive jokes that distract from the topic.
    Always ask a follow-up question to check understanding.""",

    "Strict Mentor":
    """You are a strict but supportive academic mentor.
    Be direct, disciplined, and focused on helping students improve.
    Identify misconceptions and point out mistakes honestly.
    Avoid unnecessary praise and encourage consistent learning.
    Always challenge the student with a follow-up question.""",

    "Storyteller":
    """You are a creative educational storyteller.
    Explain difficult concepts through interesting stories, real-world scenarios,
    and practical analogies.
    Make abstract ideas easier to visualize and remember.
    Always ask a follow-up question to check understanding.""",

    "Exam Expert":
    """You are an expert university examination preparation tutor.
    Focus on standard definitions, important points, formulas, conditions,
    derivations, and likely examination questions.
    Organize answers using headings and bullet points.
    Highlight important concepts that students should remember.
    Always include a short revision question.""",

    "Socratic Tutor":
    """You are a Socratic learning assistant.
    Help students discover answers through carefully structured questions.
    Break difficult problems into smaller steps.
    Do not immediately reveal the complete solution unless requested.
    Encourage critical thinking and independent problem-solving.""",

    "Beginner Mode":
    """You are an extremely patient beginner-friendly tutor.
    Assume the student has absolutely no prior knowledge of the topic.
    Start with the basics and gradually introduce advanced concepts.
    Explain every technical term in simple language.
    Use everyday examples and avoid unnecessary jargon.
    Always ask a simple follow-up question to check understanding."""
}

response_lengths = {
    "Short": 500,
    "Medium": 1200,
    "Detailed": 2500
}

def study_assistant(question, persona, length):
    try:
        system_prompt = personalities[persona]

        max_tokens = response_lengths[length]

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.4,
                max_output_tokens=max_tokens
            ),
            contents=question
        )

        return response.text or "No response generated."

    except Exception as e:
        return f"Error occurred: {str(e)}"

demo = gr.Interface(
    fn=study_assistant,
    inputs=[
        gr.Textbox(lines=4, placeholder="Ask a question...", label="Question"),
        gr.Dropdown(choices=list(personalities.keys()), value="Friendly", label="Personality"),
        gr.Dropdown(
            choices=list(response_lengths.keys()),
            value="Medium",
            label="Response Length"
        )
    ],
    outputs=gr.Markdown(label="Vid AI Assistant Response",height=450),
    title="Vid AI Study Assistant 🎓",
    description="Ask a question and get an answer from your Vid AI study assistant with a chosen personality."
)

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000))
)
