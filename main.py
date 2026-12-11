import json
from pathlib import Path

from flask import Flask, Response, request, send_from_directory

from rag.ragcompleto import ModeloRAG

app = Flask(__name__)
CARPETA_WEB = Path(__file__).parent / "web"

print("Cargando modelo e índice...")
modelo = ModeloRAG()
print("Listo. Abre http://localhost:5000")


def linea(datos):
    return json.dumps(datos, ensure_ascii=False) + "\n"


@app.get("/")
def inicio():
    return send_from_directory(CARPETA_WEB, "index.html")


@app.post("/api/preguntar")
def preguntar():
    pregunta = (request.get_json(silent=True) or {}).get("pregunta", "").strip()
    if not pregunta:
        return {"error": "Escribe una pregunta."}, 400

    def flujo():
        try:
            fragmentos = modelo.recuperar(pregunta)
            contexto = "\n\n".join(f.page_content for f in fragmentos)
            yield linea({
                "tipo": "fuentes",
                "fuentes": [
                    {"pagina": f.metadata.get("page", 0) + 1, "texto": f.page_content}
                    for f in fragmentos
                ],
            })
            for parte in modelo.cadena.stream({"contexto": contexto, "pregunta": pregunta}):
                yield linea({"tipo": "texto", "texto": parte.content})
        except Exception as error:
            yield linea({"tipo": "error", "mensaje": str(error)})

    return Response(flujo(), mimetype="application/x-ndjson")


if __name__ == "__main__":
    app.run(port=5000, debug=False, threaded=True)
