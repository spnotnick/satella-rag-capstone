import subprocess
from context import get_context

SATELLA = "satella.exe"
MODEL = "Satella-RAG-0.8B-Q8_0.gguf"
THINK = "on"
SYSTEM = ("You are Satella, a compact retrieval-grounded reasoning model. Treat the supplied evidence as the "
          "primary source of truth. Ignore irrelevant retrieved material. If the evidence is insufficient, say so.")
CONFIG = {
    "think": "off",
    "ctx": 8192,
    "temp": 0.6,
}
args = [SATELLA, MODEL, "--system", SYSTEM]
for k, v in CONFIG.items():
    args += [f"--{k}", str(v)]

def ask(question, context):
    prompt = f"### Retrieved evidence {context} ### Question {question}"
    prompt = " ".join(prompt.split())
    result = subprocess.run(
        args,
        input=prompt + "\n/quit\n",
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if "model> " not in result.stdout:
        return "Model error: " + (result.stderr.strip() or "no output")
    reply = result.stdout.split("model> ", 1)[1].rsplit("you> ", 1)[0]
    return reply.split("</think>")[-1].strip() or "(no answer)"

def main():
    print("Ask a question, or hit enter to quit")
    while True:
        question = input("\nYou> ").strip()
        if not question: break
        context = get_context(question)
        if context is list:
            context = " ".join(context)
        print("\n" + ask(question, context))

if __name__ == "__main__":
    main()