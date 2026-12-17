import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from groq import Groq
import json
import numpy as np
import sys
from qdrant_client import QdrantClient, models
import re
from sentence_transformers import CrossEncoder


load_dotenv()


# connecting to qdrant , making qdrant client , connecting to groq ka model and making groq ka client and connecting to rerank wala model too
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:

    raise ValueError("api key invalid")

client = QdrantClient(url="http://localhost:6333")
model = SentenceTransformer("intfloat/multilingual-e5-small")


groqmodel = "openai/gpt-oss-120b"
groq_client = Groq(api_key=GROQ_API_KEY)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

query = "what is temperature in llm  "
query_embedding = model.encode(f"query: {query}", normalize_embeddings=True)

# yaha pe hum points ko  retrieve kr re h jo indexing m bnaye th 

result = client.query_points(
    collection_name="youtube_rag",
    query=query_embedding.tolist(),
    limit=20,

    with_payload=True
)



context = []
sources = {}

# re ranking top 20 wale result to give only top 5 with jaada accuraccy 

pairs = []

for point in result.points:
    text =  point.payload["text"]

    pairs.append([query , text])

rerank_scores = reranker.predict(pairs)

final_score = (list(zip(result.points, rerank_scores)))
final_score.sort(key=lambda x: x[1], reverse=True)

top_5 = final_score[:5]



# yaha pe humne points m se saara data nikalre h aur sources m dere h jis se humko url miljye 
# hum url bhi construct kr re h using f strings 
# aur phir woh sab context m dere h to pass it to llm


for i, (point, _) in enumerate(top_5, start=1):
    video_id = point.payload["video_id"]
    title = point.payload["title"]
    start = point.payload["start"]
    start = int(start)
    url = f"https://www.youtube.com/watch?v={video_id}&t={start}s"

    sources[i] = {
        "title": title,
        "url": url
    }

    context.append(f"[Source {i}] {point.payload['text']}")

context = "\n\n".join(context)




# ye function h to ask the llm about the query to get top 5 wale answer 

def ask_llm(question, context):

    sys_prompt = f"""answer in 4-5 lines maximum.
                    Answer only based on this context. do not hallucinate.
                    Context: {context}
                    Cite the sources supporting your answer using [Source 1],
                    [Source 2], etc. Only cite relevant sources.
                    If the provided context is insufficient to answer the
                    question, say "This information is not available in the course.
                    If you cant provice any sources say no sources avaliable for this info"""

    system_message = {
        "role": "system",
        "content": sys_prompt
    }

    message = {
        "role": "user",
        "content": question
    }

    messages = [system_message, message]

    response = groq_client.chat.completions.create(
        model=groqmodel,
        messages=messages
    )

    answer = response.choices[0].message.content
    return answer


answer = ask_llm(query, context)

print(answer)
print("\nSources:")

# regex use kr re h to get the url and title from the sources dictionary phir usko print krware hai 

matches = re.findall(
    r"[\[【]\s*Source\s+(\d+)\s*[\]】]",
    answer,
    re.IGNORECASE
)

for match in dict.fromkeys(matches):
    source_id = int(match)

    if source_id in sources:
        print(sources[source_id]["title"])
        print(sources[source_id]["url"])