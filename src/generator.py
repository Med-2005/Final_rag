"""Generator module for LLM-based answer generation using pipeline."""

from typing import Any, Dict, List, Optional
from transformers import pipeline
from transformers import logging as hf_logging

from .models import MinimalSource
from .retriever import BM25Retriever

hf_logging.set_verbosity_error()


class RAGGenerator:
    """Encapsulates Hugging Face pipeline for grounded answer generation."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        pipe: Optional[Any] = None,
    ) -> None:
        """Initialize generator with model name and optional pipeline."""
        self.model_name = model_name
        self.pipe = pipe

    def load_model(self) -> Any:
        """Lazy load text-generation pipeline."""
        if self.pipe is None:
            self.pipe = pipeline("text-generation", model=self.model_name)
        return self.pipe

    def build_messages(
        self, question: str, sources: List[MinimalSource]
    ) -> List[Dict[str, str]]:
        """Construct grounded chat messages using retrieved sources."""
        context = "\n\n".join(
            BM25Retriever.extract_chunk_text(s) for s in sources
        )
        return [
            {
                "role": "user",
                "content": (
                    "Answer the question concisely using "
                    "only the provided context.\n\n"
                    f"Context:\n{context}\n\n"
                    f"Question:\n{question}"
                ),
            }
        ]

    def generate_answer(
        self,
        question: str,
        sources: List[MinimalSource],
        max_new_tokens: int = 150,
        max_length: int = 4096,
    ) -> str:
        """Generate answer from prompt and retrieved context."""
        pipe: Any = self.load_model()
        messages = self.build_messages(question, sources)

        prompt = pipe.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        outputs = pipe(
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            truncation=True,
            max_length=max_length
        )

        generated_text: str = str(outputs[0]["generated_text"])
        return generated_text[len(prompt):].strip()
