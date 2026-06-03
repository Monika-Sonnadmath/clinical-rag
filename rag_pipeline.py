"""
clinical-rag: Ask questions about clinical documents using AI.

Built from experience working with healthcare documents day to day —
where the challenge isn't just building a RAG pipeline, it's making
one that handles the kind of messy, real-world documents that
clinical teams actually work with.
"""

import os
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class RAGConfig:
    """
    Configuration for the RAG pipeline.

    Example:
        config = RAGConfig(
            model="gpt-4o-mini",
            chunk_size=500,
            chunk_overlap=50,
            retrieval_k=4,
        )
    """
    model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    chunk_size: int = 500
    chunk_overlap: int = 50
    retrieval_k: int = 4
    temperature: float = 0.0       # deterministic — important for clinical accuracy
    persist_directory: str = "./vector_db"
    system_prompt: str = (
        "You are a helpful assistant that answers questions about clinical documents. "
        "Answer only from the provided context. If the answer is not in the context, "
        "say so clearly — do not guess or make up information. "
        "In a clinical setting, accuracy matters more than completeness."
    )


@dataclass
class RAGResponse:
    """Response from the RAG pipeline."""
    answer: str
    sources: list[str] = field(default_factory=list)
    confidence: str = "unknown"   # high / medium / low — based on retrieval score

    @property
    def has_answer(self) -> bool:
        return bool(self.answer and "don't know" not in self.answer.lower()
                    and "not in the context" not in self.answer.lower())


class ClinicalRAG:
    """
    RAG pipeline for querying clinical PDF documents.

    Loads PDFs, chunks them, embeds them into a vector store,
    and answers questions using an LLM grounded in the document content.

    Designed for clinical documents — prioritises accuracy over creativity.
    Temperature is set to 0 by default because in healthcare, a confident
    wrong answer is worse than an honest "I don't know."

    Example:
        rag = ClinicalRAG()
        rag.load_documents("./documents/")
        response = rag.ask("What medications were prescribed?")
        print(response.answer)
        print(response.sources)
    """

    def __init__(self, config: RAGConfig = None):
        self.config = config or RAGConfig()
        self._vectorstore = None
        self._chain = None
        self._check_dependencies()

    def _check_dependencies(self):
        try:
            import langchain  # noqa
            import chromadb   # noqa
        except ImportError:
            logger.warning(
                "langchain or chromadb not installed. "
                "Run: pip install langchain langchain-openai langchain-chroma chromadb pypdf"
            )

    def load_documents(self, path: str | Path) -> int:
        """
        Load all PDFs from a file or directory into the vector store.

        Args:
            path: Path to a single PDF or a folder of PDFs.

        Returns:
            Number of document chunks indexed.
        """
        from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        from langchain_openai import OpenAIEmbeddings
        from langchain_chroma import Chroma

        path = Path(path)

        # Load documents
        if path.is_dir():
            loader = DirectoryLoader(str(path), glob="**/*.pdf", loader_cls=PyPDFLoader)
        elif path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(path))
        else:
            raise ValueError(f"Expected a PDF file or directory, got: {path}")

        documents = loader.load()
        logger.info(f"Loaded {len(documents)} pages from {path}")

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(documents)
        logger.info(f"Split into {len(chunks)} chunks")

        # Embed and store
        embeddings = OpenAIEmbeddings(model=self.config.embedding_model)
        self._vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=self.config.persist_directory,
        )
        logger.info(f"Indexed {len(chunks)} chunks into vector store")
        return len(chunks)

    def load_existing(self) -> bool:
        """
        Load a previously persisted vector store without re-processing documents.

        Returns:
            True if loaded successfully, False if no persisted store found.
        """
        from langchain_openai import OpenAIEmbeddings
        from langchain_chroma import Chroma

        if not Path(self.config.persist_directory).exists():
            return False

        embeddings = OpenAIEmbeddings(model=self.config.embedding_model)
        self._vectorstore = Chroma(
            persist_directory=self.config.persist_directory,
            embedding_function=embeddings,
        )
        logger.info(f"Loaded existing vector store from {self.config.persist_directory}")
        return True

    def ask(self, question: str) -> RAGResponse:
        """
        Ask a question about the loaded documents.

        Args:
            question: Natural language question.

        Returns:
            RAGResponse with the answer and source document references.
        """
        if self._vectorstore is None:
            raise RuntimeError("No documents loaded. Call load_documents() first.")

        from langchain_openai import ChatOpenAI
        from langchain.chains import RetrievalQA
        from langchain.prompts import PromptTemplate

        llm = ChatOpenAI(
            model=self.config.model,
            temperature=self.config.temperature,
        )

        prompt = PromptTemplate(
            template=(
                f"{self.config.system_prompt}\n\n"
                "Context:\n{context}\n\n"
                "Question: {question}\n\n"
                "Answer:"
            ),
            input_variables=["context", "question"],
        )

        chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self._vectorstore.as_retriever(
                search_kwargs={"k": self.config.retrieval_k}
            ),
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt},
        )

        result = chain.invoke({"query": question})
        answer = result["result"]
        source_docs = result.get("source_documents", [])

        sources = list({
            doc.metadata.get("source", "unknown")
            for doc in source_docs
        })

        # Simple confidence heuristic
        if len(source_docs) >= 3:
            confidence = "high"
        elif len(source_docs) >= 1:
            confidence = "medium"
        else:
            confidence = "low"

        return RAGResponse(answer=answer, sources=sources, confidence=confidence)

    def ask_batch(self, questions: list[str]) -> list[RAGResponse]:
        """Ask multiple questions at once."""
        return [self.ask(q) for q in questions]
