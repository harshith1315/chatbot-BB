import json
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


file_path = 'summaries.json'
with open(file_path, 'r',encoding="utf-8") as f:
    data = json.load(f)
# print(data)

embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ Model downloaded")
texts = [item["summary"] for item in data]

embeddings = embedder.encode(texts, convert_to_numpy=True)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

id_to_metadata = {
    i: {
        "pdf_file": data[i]["pdf_file"],
        "page_number": data[i]["page_number"],
        "summary": data[i]["summary"]
    }
    for i in range(len(data))
}

def search(query, k=2):
    query_vec = embedder.encode([query], convert_to_numpy=True)
    D, I = index.search(query_vec, k)
    results = [id_to_metadata[idx] for idx in I[0] if idx != -1]
    return results

# Example search
query = "Asset Replacement"
results = search(query, k=2)

print("🔍 Search Results:")
for r in results:
    print(r)