from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.config import TAMANO_FRAGMENTO, TRASLAPE
from rag.CargarDocumento import CargarDocumento

class DividirChunks(object):
    def __init__(self):
        self.divisor = RecursiveCharacterTextSplitter(
            chunk_size=TAMANO_FRAGMENTO,
            chunk_overlap=TRASLAPE,
        )


    def dividir(self):
        doc = CargarDocumento()
        documentos = doc.cargar()
        fragmentos = self.divisor.split_documents(documentos)
        return fragmentos