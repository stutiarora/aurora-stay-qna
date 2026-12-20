
from langchain_openai import ChatOpenAI
import os
import re

# Retrieve the top-k relevant chunks from the vector store
# Map lower-case aliases (code, property name, city) to the property code, built from the chunk metadata
def property_aliases(vectorstore):
    aliases = {}
    for d in vectorstore.docstore._dict.values():
        code, name = d.metadata.get("property_code"), d.metadata.get("property_name")
        if not code:
            continue
        place, _, city = name.partition(",")                  # "Brickell", " Miami FL"
        city = re.sub(r"\s+[A-Z]{2}$", "", city.strip())      # drop the state code
        for alias in {code, place.strip(), place.split()[0], city}:
            if alias:
                aliases[alias.lower()] = code
    return aliases

def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Property-aware step: when the query names a property, also pull that property's own rows,
    # because plain similarity search often returns another property's row instead
    q = query.lower()
    codes = {c for a, c in property_aliases(vectorstore).items() if re.search(rf"\b{re.escape(a)}\b", q)}
    extra = []
    for code in sorted(codes):
        extra += vectorstore.similarity_search(
            query, k=2, fetch_k=vectorstore.index.ntotal, filter={"property_code": code}
        )
    extra = extra[: max(1, k // 2)]          # leave room for the general results

    merged, seen = [], set()
    for d in extra + results:
        if d.page_content not in seen:
            seen.add(d.page_content)
            merged.append(d)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in merged[:k]
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies for AuroraStay Hotels.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Include all relevant information needed to answer the query completely.
    4. Do not omit important conditions, fees, deadlines, limitations, or exceptions.
    5. Focus only on information directly relevant to the user's query.
    6. Do not include unrelated information from the retrieved policy information.
    7. Answer the user's specific question directly and ensure the response addresses what was asked.
    8. Keep the answer concise, clear, and easy to understand.
    9. Do not invent fees, deadlines, limits, conditions, or property-specific rules.
    10. If the information is insufficient, say:
        "The available policy documents do not contain enough information to answer this question."
        If the retrieved information conflicts, clearly mention the conflict.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-6-luna",
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
