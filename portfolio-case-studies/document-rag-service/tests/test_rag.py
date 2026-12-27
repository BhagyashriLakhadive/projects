from pathlib import Path
import tempfile
import unittest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from rag_service.documents import build_chunks, read_document
from rag_service.retrieval import LexicalIndex, DenseIndex, Ollama
from rag_service.service import make_answer, ABSTAIN
from rag_service.api import create_app
from evaluate import evaluate
import importlib.util

DATA=Path(__file__).resolve().parent.parent/"data"

class FakeGenerator:
    def __init__(self, response):
        self.response=response
    def generate(self,messages):
        return self.response

class FakeEmbedder:
    def embed(self,texts):
        return [[1.,0.] if "invoice" in t.lower() else [0.,1.] for t in texts]

class TestRAG(unittest.TestCase):
    def setUp(self):
        self.chunks=build_chunks(DATA)
        self.index=LexicalIndex(self.chunks)
    def test_citations_and_abstention(self):
        response=make_answer("What are standard payment terms?",self.index)
        self.assertEqual(response["sources"][0]["source"],"payment_policy.txt")
        self.assertIn(response["sources"][0]["id"],response["answer"])
        self.assertEqual(make_answer("neptune volcanoes",self.index)["answer"],ABSTAIN)
    def test_generated_citation_validation(self):
        q="What is the invoice policy?"
        h=self.index.search(q)[0]
        good=make_answer(q,self.index,FakeGenerator(f"Demonstration [{h.chunk.id}]"))
        self.assertEqual(good["mode"],"generated")
        invalid=make_answer(q,self.index,FakeGenerator("Unsupported [D999-P1-C1]"))
        self.assertEqual(invalid["mode"],"abstained")
    def test_api(self):
        client=TestClient(create_app(DATA,"lexical"))
        self.assertEqual(client.get("/health").status_code,200)
        response=client.post("/ask",json={"question":"Where should API credentials be stored?"})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()["mode"],"extractive")
        self.assertEqual(client.post("/ask",json={"question":"x"}).status_code,422)
    def test_document_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            (folder/"one.txt").write_text("word "*45,encoding="utf-8")
            c=build_chunks(folder,words=15,overlap=5)
            self.assertGreater(len(c),1)
            self.assertEqual(c[0].page,1)
            pdf=folder/"blank.pdf"
            writer=PdfWriter()
            writer.add_blank_page(width=100,height=100)
            with pdf.open("wb") as f: writer.write(f)
            with self.assertRaises(ValueError): read_document(pdf)
        with self.assertRaises(ValueError): Ollama("http://example.com")
    def test_evaluation(self):
        result=evaluate()
        self.assertEqual(result["answerable_queries"],10)
        self.assertGreaterEqual(result["hit_at_3"],0.8)
    @unittest.skipUnless(importlib.util.find_spec("qdrant_client"),"Optional local Qdrant dependency")
    def test_dense_qdrant_with_fake_embeddings(self):
        index=DenseIndex(self.chunks,FakeEmbedder())
        result=index.search("invoice",k=2,threshold=0.5)
        self.assertTrue(result)
        self.assertGreaterEqual(result[0].score,0.5)

if __name__=="__main__":
    unittest.main()
