from flask import Flask, request, render_template_string
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests
import pandas as pd

app = Flask(__name__, static_folder="static")

def create_embedding(text_list):
    r = requests.post("http://127.0.0.1:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })
    return r.json().get("embeddings", [])

def inference(prompt):
    r = requests.post("http://127.0.0.1:11434/api/generate", json={
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    })
    return r.json().get("response", "")

df = joblib.load("embeddings.joblib")

@app.route("/", methods=["GET", "POST"])
def home():
    answer = ""
    if request.method == "POST":
        q = request.form.get("question", "").strip()
        if q:
            q_emb = create_embedding([q])
            if q_emb:
                q_vec = q_emb[0]

                # Stable stack
                all_vecs = np.vstack(df["embedding"].values)
                sims = cosine_similarity(all_vecs, [q_vec]).flatten()

                top_idx = sims.argsort()[::-1][:5]
                top_chunks = df.loc[top_idx]

                # Manually join chunk texts for clean prompting
                chunk_info = ""
                for _, row in top_chunks.iterrows():
                    chunk_info += f"\nChunk #{row['number']}: {row['text']}"

                prompt = f"""
Course: Apna College HTML & CSS
Answer strictly from these chunks only.

Relevant subtitle text:
{chunk_info}

User Question: {q}

Rules:
1. Use only chunk text and youe mind also .
2. No JSON in answer.
3. Mention which chunk number contains the info.
4. If unrelated, refuse.

Now answer:
"""
                answer = inference(prompt)

    return render_template_string("""
<!DOCTYPE html>
<html>
<head>
  <title>RAG BASED AI</title>
  <link rel="stylesheet" href="/static/style.css">
</head>
<body>
  <div class="container">
    <h2 align="center">Ask Anything...</h2>
    <form method="POST">
      <div class="input-box">
        <input name="question" placeholder="Type your question..." required/>
        <button type="submit">Submit</button>
      </div>
    </form>

    <h3>Answer:</h3>
    <div class="answer-box">
      <p>{{ans}}</p>
    </div>
  </div>

  <script>
    document.addEventListener("mousemove", (e) => {
      document.body.style.background = 
        `radial-gradient(circle at ${e.clientX}px ${e.clientY}px, #ffffff, #b0b0b0)`;
    });
  </script>

</body>
</html>
""", ans=answer)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5010, debug=True)
