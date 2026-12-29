
import json
from pathlib import Path

RAG_FOLDER = Path(__file__).parent

CONFIG_PATH = RAG_FOLDER / "rag_config_final.json"


def load_rag_config():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:

        return json.load(file)


def ask_shoresense_final(
    question,
    species,
    vector_db,
    rag_chain,
    k=4
):

    config = load_rag_config()

    species_sources = config["supported_species"]

    if species is not None:

        species = species.strip().lower()

    if species is not None and species not in species_sources:

        return {
            "question": question,
            "species": species,
            "answer": "Species not recognized. Please select one of the six supported species.",
            "sources": [],
            "retrieved_documents": 0
        }

    if species is None:

        retrieved_docs = vector_db.similarity_search(
            question,
            k=k
        )

    else:

        retrieved_docs = vector_db.similarity_search(
            question,
            k=k,
            filter={"source": species_sources[species]}
        )

    if not retrieved_docs:

        return {
            "question": question,
            "species": species,
            "answer": "The available knowledge base does not provide this information.",
            "sources": [],
            "retrieved_documents": 0
        }

    context = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'Unknown')}\n"
        f"{doc.page_content}"
        for doc in retrieved_docs
    )

    answer = rag_chain.invoke({
        "question": question,
        "context": context
    })

    sources = list(dict.fromkeys(
        doc.metadata.get("source", "Unknown")
        for doc in retrieved_docs
    ))

    return {
        "question": question,
        "species": species,
        "answer": answer,
        "sources": sources,
        "retrieved_documents": len(retrieved_docs)
    }
