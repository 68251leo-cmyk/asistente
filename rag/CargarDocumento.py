from langchain_community.document_loaders import PyPDFLoader
from rag.config import RUTA_PDF

class CargarDocumento(object):
    def __init__(self):
        self.loader = PyPDFLoader(RUTA_PDF)

    def cargar(self):
        documents = self.loader.load()
        print(f"Se crearon {len(documents)} Document")
        return documents