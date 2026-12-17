
from qdrant_client import QdrantClient, models
import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from groq import Groq
import json 
import numpy as np
import sys


client = QdrantClient(url="http://localhost:6333")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Connected to LOCAL QDRANT")



if not client.collection_exists("youtube_rag"):
    client.create_collection(
        collection_name="youtube_rag",
        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
    )



def read():

    with open(r"C:\Users\rajatt\Desktop\youtube rag\chunks\all_chunks.json" , "r" , encoding="utf-8") as f:
        all_chunks =json.load(f)

    knowledge_base = []

    for chunk in all_chunks:
        knowledge_base.append(chunk["text"])
    
    return all_chunks, knowledge_base

all_chunks, document = read()
document_embeddings = model.encode(document)


points = []

for i,embedding in enumerate(document_embeddings):
     point = models.PointStruct(
        id=i,
        vector=embedding.tolist(),
        payload=all_chunks[i]
    )
     points.append(point)


client.upsert(
    collection_name="youtube_rag",
    points=points,
    wait=True
)

client.close()