from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

from rag.config import ARCHIVO_INDICE, MODELO_EMBEDDINGS, FRAGMENTOS_POR_PREGUNTA

from rag.CargarDocumento import CargarDocumento
from rag.dividir_chunks import DividirChunks

class Buscar(object):
    def __init__(self):
        self.embeddings = OllamaEmbeddings(model=MODELO_EMBEDDINGS)
       
    def obtener_indice(self):
        if ARCHIVO_INDICE.exists():
            print("Índice recuperado desde JSON.")
            return InMemoryVectorStore.load(str(ARCHIVO_INDICE), self.embeddings)

        print("Creando índice, puede tardar unos minutos...")
        #load = CargarDocumento()
        div = DividirChunks()

        fragmentos = div.dividir()

        indice = InMemoryVectorStore(self.embeddings)
        indice.add_documents(fragmentos)
        indice.dump(str(ARCHIVO_INDICE))

        print(f"{len(fragmentos)} fragmentos indexados y guardados.")
        return indice

    def buscar(self):
        indice = self.obtener_indice()

        while True:
            pregunta = input("\nBuscar (o 'salir'): ").strip()
            if pregunta.lower() == "salir":
                break
            if not pregunta:
                continue

            resultados = indice.similarity_search_with_score(pregunta, k=FRAGMENTOS_POR_PREGUNTA)

            for posicion, (fragmento, puntaje) in enumerate(resultados, start=1):
                pagina = fragmento.metadata.get("page", 0) + 1
                print(f"\n#{posicion} | similitud {puntaje:.3f} | página {pagina}")
                print(fragmento.page_content[:300], "...")