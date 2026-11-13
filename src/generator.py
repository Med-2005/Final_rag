"""Generator module for LLM-based answer generation using retrieved context."""

from typing import Any, Dict, List, Optional, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .models import MinimalSource
from .retriever import get_chunk


class RAGGenerator:
    """Encapsulates LLM loading, prompt construction, and answer generation."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        tokenizer: Optional[Any] = None,
        model: Optional[Any] = None,
    ) -> None:
        """Initialize generator with model specification.

        Args:
            model_name: Pretrained model identifier or path.
            tokenizer: Pre-initialized tokenizer instance.
            model: Pre-initialized language model instance.
        """
        self.model_name = model_name
        self.tokenizer = tokenizer
        self.model = model

    def load_model(self) -> Tuple[Any, Any]:
        """Ensure tokenizer and language model are loaded."""
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.model is None:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
        return self.tokenizer, self.model

    def build_messages(
        self, question: str, sources: List[MinimalSource]
    ) -> List[Dict[str, str]]:
        """Construct chat messages with question and retrieved context.

        Args:
            question: Question prompt string.
            sources: List of retrieved context sources.
        """
        context = "\n\n".join(get_chunk(s) for s in sources)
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
        """Format retrieved context and generate a grounded answer.

        Args:
            question: User question string.
            sources: List of retrieved context sources.
            max_new_tokens: Maximum tokens to generate.
            max_length: Maximum allowed context window length.
        """
        tok, mdl = self.load_model()
        messages = self.build_messages(question, sources)

        inputs = tok.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
            truncation=True,
            max_length=max_length,
        )

        with torch.inference_mode():
            outputs = mdl.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        input_length = len(inputs["input_ids"][0])
        decoded = tok.decode(
            outputs[0][input_length:],
            skip_special_tokens=True,
        )
        return str(decoded).strip()


def load_generator(
    model_name: str = "Qwen/Qwen3-0.6B"
) -> Tuple[Any, Any]:
    """Legacy helper to load tokenizer and model.

    Args:
        model_name: Model identifier string.
    """
    generator = RAGGenerator(model_name=model_name)
    return generator.load_model()


def generate_answer(
    question: str,
    sources: List[MinimalSource],
    tokenizer: Any,
    model: Any,
) -> str:
    """Legacy helper to generate answer using given model and tokenizer.

    Args:
        question: Question prompt string.
        sources: List of retrieved sources.
        tokenizer: Pretrained tokenizer instance.
        model: Pretrained language model instance.
    """
    generator = RAGGenerator(tokenizer=tokenizer, model=model)
    return generator.generate_answer(question, sources)
