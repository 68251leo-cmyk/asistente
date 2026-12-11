from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from rag.config import MODELO_CHAT, FRAGMENTOS_POR_PREGUNTA
from rag.buscar import Buscar

class ModeloRAG:
    def __init__(self):
        self.modelo = ChatOllama(model=MODELO_CHAT, temperature=0.1)
        search = Buscar()
        self.indice = search.obtener_indice()

        self.plantilla = ChatPromptTemplate.from_messages([
            ("system",
             "Eres un asistente que responde en español. "
             "Responde únicamente con la información del contexto. "
             "Si la respuesta no está en el contexto, di que no la "
             "encuentras en el documento.\n\nContexto:\n{contexto}"),
            ("human", "{pregunta}"),
        ])
        self.cadena = self.plantilla | self.modelo

    def recuperar(self, pregunta):
        return self.indice.similarity_search(pregunta, k=FRAGMENTOS_POR_PREGUNTA)

    def generar_respuesta(self):
        while True:
            pregunta = input("\nUsuario: ").strip()

            if pregunta.lower() == "salir":
                break
            if not pregunta:
                continue

            mostrar_contexto = pregunta.lower().startswith("contexto ")
            if mostrar_contexto:
                pregunta = pregunta[len("contexto "):]

            fragmentos = self.recuperar(pregunta)
            contexto = "\n\n".join(f.page_content for f in fragmentos)

            if mostrar_contexto:
                print("\n--- Contexto enviado al modelo ---")
                print(contexto)
                print("--- Fin del contexto ---\n")

            try:
                respuesta = self.cadena.invoke({"contexto": contexto, "pregunta": pregunta})
            except Exception as error:
                print(f"Error al consultar el modelo: {error}")
                continue

            print("IA:", respuesta.content)

            paginas = sorted({f.metadata.get("page", 0) + 1 for f in fragmentos})
            print("Fuentes: páginas", ", ".join(map(str, paginas)))