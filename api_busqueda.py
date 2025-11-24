from flask import Flask, request, jsonify
from flask_cors import CORS
from supabase import create_client
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os

app = Flask(__name__)
CORS(app)  # permite llamadas desde tu web

# === Configuración ===
SUPABASE_URL = "https://mwjiamhduudozprnwjpm.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Im13amlhbWhkdXVkb3pwcm53anBtIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NjE1ODgzNTYsImV4cCI6MjA3NzE2NDM1Nn0.Rjl8KAJXDcBou0hm3HBVtSOmXhesAY42vcYwK1hvFbE"

supa = create_client(SUPABASE_URL, SUPABASE_KEY)
model = SentenceTransformer("all-MiniLM-L6-v2")

# === Cargar embeddings una sola vez ===
print("🔄 Cargando embeddings desde Supabase...")
response = supa.schema("public").table("embeddings_empresas").select(
    "empresa_id, texto_descriptivo, embedding_text, empresas(nombre, descripcion, sitio_web)"
).limit(5000).execute()

data = response.data or []
nombres, descripciones, sitios, embeddings = [], [], [], []

for row in data:
    vector_str = row.get("embedding_text")
    if not vector_str:
        continue

    vector_str = vector_str.strip("[]")
    vals = [v for v in vector_str.split(",") if v.strip() != ""]
    if not vals:
        continue

    vector = np.array([float(x) for x in vals])

    nombre = row["empresas"]["nombre"] if row.get("empresas") else "—"
    desc = row["empresas"]["descripcion"] if row.get("empresas") else ""
    sitio = row["empresas"]["sitio_web"] if row.get("empresas") else ""

    nombres.append(nombre)
    descripciones.append(desc)
    sitios.append(sitio)
    embeddings.append(vector)

if not embeddings:
    print("⚠️ No se encontraron embeddings en la base.")
    embeddings = np.zeros((1, 3))  # placeholder
else:
    embeddings = np.vstack(embeddings)
    print(f"✅ {len(embeddings)} embeddings cargados.")


@app.route("/buscar", methods=["GET"])
def buscar():
    consulta = request.args.get("q", "").strip().lower()
    if not consulta:
        return jsonify({"error": "Debe ingresar una consulta."}), 400

    query_vector = model.encode(consulta).reshape(1, -1)
    similitudes = cosine_similarity(query_vector, embeddings)[0]
    indices_ordenados = np.argsort(similitudes)[::-1][:5]

    resultados = []
    for i in indices_ordenados:
        resultados.append({
            "nombre": nombres[i],
            "descripcion": descripciones[i],
            "sitio_web": sitios[i],
            "similitud": float(similitudes[i])
        })

    return jsonify(resultados)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
