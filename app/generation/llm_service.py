from groq import Groq

from app.models.schemas import RetrievedChunk


class LLMService:
    """Generates answers grounded in retrieved document chunks using Groq."""

    def __init__(self, api_key: str, model_name: str) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self._client: Groq | None = None

    def _get_client(self) -> Groq:
        """Create the Groq client only when needed."""
        if not self.api_key:
            raise ValueError("llm_api_key is missing. Set it in your .env file.")
        if self._client is None:
            self._client = Groq(api_key=self.api_key)
        return self._client

    def build_context(self, chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks into a readable context block for the LLM."""
        parts: list[str] = []
        for chunk in chunks:
            header = f"[Source: {chunk.source_file}, Page {chunk.page_number}]"
            parts.append(f"{header}\n{chunk.text}")
        return "\n\n".join(parts)

    def generate_answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        """Answer the question using only the provided document chunks."""
        if not chunks:
            return "I could not find relevant information in the uploaded documents."

        context = self.build_context(chunks)
        system_prompt = (
            "You are a helpful document assistant. Answer the user's question "
            "using ONLY the provided context. If the answer is not in the context, "
            "say you do not know. Cite the source file and page number when possible."
        )
        user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content or ""

