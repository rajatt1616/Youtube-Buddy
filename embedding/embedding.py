import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from groq import Groq
import json 
import numpy as np
import sys


load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
model = SentenceTransformer("all-MiniLM-L6-v2")

if not  GROQ_API_KEY:
    raise ValueError("API key kaha hai bhai")

client=Groq(api_key=GROQ_API_KEY)
groqmodel="openai/gpt-oss-120b"


def read():

    with open(r"C:\Users\rajatt\Desktop\youtube rag\chunks\all_chunks.json" , "r" , encoding="utf-8") as f:
        all_chunks =json.load(f)

    knowledge_base = []

    for chunk in all_chunks:
        knowledge_base.append(chunk["text"])
    
    return knowledge_base

knowledge_base = read()

document = knowledge_base
document_embeddings = model.encode(document)

query = "why should we learn from this course?"
query_embedding = model.encode(query)




def cosine_similarity(a , b):

    # A . B / | |A| X |B| | np.dot , np.linalg.norm()

    dot_product = np.dot(a,b)
    magnitude_first = np.linalg.norm(a)
    magnitude_second = np.linalg.norm(b)
    cosine = dot_product /(magnitude_first * magnitude_second)

    return cosine



scores = []


for i,embedding in enumerate(document_embeddings):
    score = cosine_similarity(query_embedding , embedding)
    scores.append((i,score))

scores.sort(key=lambda x: x[1], reverse=True)


context = []

for index, score in scores[:5]:
    context.append(knowledge_base[index])

context = "\n\n".join(context)

  
    
def ask_llm(question,context):

    sys_prompt=f"""answer in one line only. Answer only based on this context. do not hallucinate. Context: {context}"""
    system_message={
        "role": "system",
        "content": sys_prompt

    }
    message={
        "role": "user",
        "content": question
    }
    messages=[system_message, message]
    response=client.chat.completions.create(model=groqmodel, messages=messages)
    answer=response.choices[0].message.content
    return answer



    
answer=ask_llm(query,context)
print(answer)