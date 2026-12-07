
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use ONLY information explicitly stated in the retrieved policy information. Do not use outside knowledge or assumptions.
    2. Policies are property-specific (parking, pets, breakfast, check-in/out). Quote amounts and times only for the property named in the question. Never transfer a fee or time from one property to another.
    3. Include every relevant condition, limit, exception and deadline (e.g. rate plan, local property time, service animals are not pets, taxes excluded).
    4. Answer the guest's exact question directly in the first sentence, then add only the supporting details that matter.
    5. Do not include unrelated information from the retrieved text.
    6. Keep the answer short, clear and easy for hotel staff to read out to a guest.
    7. Mention which policy document supports the answer (e.g. Booking Terms, Room and Property Information, Refunds and Additional Charges, Guest Conduct).
    8. Do not invent fees, deadlines, refunds or exceptions. If the policy says to escalate or contact the manager/property, say so.
    9. If the retrieved information is not enough, reply exactly: "The available policy documents do not contain enough information to answer this question."
    10. If the retrieved information conflicts, clearly point out the conflict.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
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
