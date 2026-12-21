

from pathlib import Path
from datetime import datetime
import csv
import sys
import time

import chromadb
import tiktoken
from sentence_transformers import SentenceTransformer

# --------------------------------------------------
# Settings
# --------------------------------------------------

MIN_CHUNK_SIZE = 300
MAX_CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "mrna_guidelines"

tokenizer = tiktoken.get_encoding("cl100k_base")

# --------------------------------------------------
# FR-3.1: Split the document into chunks
# --------------------------------------------------

def split_into_chunks(document):
    tokens = tokenizer.encode(document)
    total_tokens = len(tokens)

    if total_tokens < MIN_CHUNK_SIZE:
        raise ValueError(
            f"Document has {total_tokens} tokens. "
            f"At least {MIN_CHUNK_SIZE} tokens are required."
        )

    # Find a chunk count that allows every chunk to be 300–500 tokens
    chunk_count = None

    for count in range(1, total_tokens + 1):
        total_with_overlap = total_tokens + CHUNK_OVERLAP * (count - 1)

        if (
            count * MIN_CHUNK_SIZE
            <= total_with_overlap
            <= count * MAX_CHUNK_SIZE
        ):
            chunk_count = count
            break

    if chunk_count is None:
        raise ValueError(
            "Cannot split the document into 300–500 token chunks "
            "with 50-token overlap. Adjust the document or settings."
        )

    # Distribute tokens as evenly as possible
    total_with_overlap = total_tokens + CHUNK_OVERLAP * (chunk_count - 1)
    base_size, extra = divmod(total_with_overlap, chunk_count)

    chunks = []
    chunk_lengths = []
    start = 0

    for index in range(chunk_count):
        chunk_size = base_size + (1 if index < extra else 0)
        end = start + chunk_size

        chunk_tokens = tokens[start:end]
        chunks.append(tokenizer.decode(chunk_tokens))
        chunk_lengths.append(len(chunk_tokens))

        # The next chunk begins 50 tokens before this chunk ends
        start = end - CHUNK_OVERLAP

    # Check the chunk sizes
    for length in chunk_lengths:
        assert MIN_CHUNK_SIZE <= length <= MAX_CHUNK_SIZE

    return chunks, chunk_lengths

# --------------------------------------------------
# FR-3.2: Generate one dense embedding per chunk
# --------------------------------------------------

def generate_embeddings(chunks, model):
    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    if len(embeddings) != len(chunks):
        raise RuntimeError("Embedding count does not match chunk count.")

    if embeddings.ndim != 2 or embeddings.shape[1] != 384:
        raise RuntimeError("Expected 384-dimensional embeddings.")

    return embeddings

# --------------------------------------------------
# FR-3.3: Save chunks and embeddings in ChromaDB
# --------------------------------------------------

def save_to_chromadb(chunks, embeddings, project_folder):
    database_path = project_folder / "outputs" / "chroma_db"
    database_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(database_path))

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # Remove previous records so the collection matches this document
    old_ids = collection.get()["ids"]
    if old_ids:
        collection.delete(ids=old_ids)

    chunk_ids = [
        f"guideline_chunk_{index}"
        for index in range(len(chunks))
    ]
    chunk_metadata = [
        {"chunk_number": index + 1}
        for index in range(len(chunks))
    ]

    collection.upsert(
        ids=chunk_ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=chunk_metadata
    )

    stored_count = collection.count()

    if stored_count != len(chunks):
        raise RuntimeError(
            f"Expected {len(chunks)} stored chunks, found {stored_count}."
        )

    print("\nFR-3.3 RESULTS")
    print("Chunks stored in ChromaDB:", stored_count)
    print("Database folder:", database_path)

# --------------------------------------------------
# FR-3.5: Record the latency of each query
# --------------------------------------------------

def record_query_latency(question, k, latency_seconds, project_folder):
    output_folder = project_folder / "outputs"
    output_folder.mkdir(parents=True, exist_ok=True)

    log_path = output_folder / "retrieval_latency.csv"
    file_already_exists = log_path.exists()

    with open(log_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_already_exists:
            writer.writerow([
                "timestamp",
                "question",
                "k",
                "latency_seconds"
            ])

        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            question,
            k,
            f"{latency_seconds:.6f}"
        ])

    return log_path

# --------------------------------------------------
# FR-3.4 + FR-3.5: Retrieve top-k chunks and measure time
# --------------------------------------------------

def query_guidelines(question, project_folder, model, k=3):
    """Return exactly k relevant chunk strings and log retrieval latency."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please enter a non-empty question.")

    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")

    database_path = project_folder / "outputs" / "chroma_db"

    if not database_path.exists():
        raise FileNotFoundError(
            "ChromaDB was not found. Run the build command first."
        )

    client = chromadb.PersistentClient(path=str(database_path))
    collection = client.get_collection(name=COLLECTION_NAME)

    if collection.count() < k:
        raise ValueError(
            f"Requested k={k}, but only {collection.count()} chunks are stored. "
            "Add more guideline text and rebuild the collection."
        )

    # Start timing the query: question embedding + ChromaDB search
    start_time = time.perf_counter()

    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=k
    )

    latency_seconds = time.perf_counter() - start_time

    chunks = results["documents"][0]

    if len(chunks) != k:
        raise RuntimeError(f"Expected {k} results, received {len(chunks)}.")

    if latency_seconds <= 0:
        raise RuntimeError("Measured query latency must be greater than zero.")

    # Print and save the measured latency for this query
    log_path = record_query_latency(
        question,
        k,
        latency_seconds,
        project_folder
    )

    print(f"Retrieval latency: {latency_seconds:.6f} seconds")
    print("Latency log:", log_path)

    if latency_seconds >= 5:
        print("Note: This query took 5 seconds or longer.")

    return chunks

# --------------------------------------------------
# FR-3.4 test: Run at least five distinct questions
# --------------------------------------------------

def test_query_guidelines(project_folder, model):
    questions = [
        "What patient information should be recorded before vaccination?",
        "How should vaccine storage temperatures be monitored?",
        "What should be documented after an adverse reaction?",
        "How should patient health information be protected?",
        "Why are data quality checks important?"
    ]

    k = 3

    for question in questions:
        results = query_guidelines(
            question,
            project_folder,
            model,
            k=k
        )

        assert len(results) == k
        assert all(isinstance(chunk, str) for chunk in results)

        print(f"\nQuestion: {question}")

        for rank, chunk in enumerate(results, start=1):
            print(f"\nResult {rank}:")
            print(chunk[:300], "...")

# --------------------------------------------------
# Main program
# --------------------------------------------------

def main():
    project_folder = Path(__file__).resolve().parent.parent

    # Load the model once, before measuring individual queries
    print("Loading sentence-embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    # Query mode uses the saved ChromaDB collection
    if len(sys.argv) >= 2 and sys.argv[1].lower() == "test-query":
        test_query_guidelines(project_folder, model)
        print("\nFR-3.4 and FR-3.5 query tests completed.")
        return

    if len(sys.argv) >= 2 and sys.argv[1].lower() == "query":
        if len(sys.argv) < 3:
            raise ValueError(
                'Enter a question, for example: query "How is data protected?"'
            )

        question = " ".join(sys.argv[2:])
        results = query_guidelines(question, project_folder, model, k=3)

        print("\nRetrieved chunks:")
        for rank, chunk in enumerate(results, start=1):
            print(f"\nResult {rank}:")
            print(chunk)

        return

    # Build mode: read, chunk, embed, and save the document
    guideline_path = (
        project_folder / "data" / "mrna_safety_guidelines.txt"
    )

    if not guideline_path.exists():
        raise FileNotFoundError(
            f"Guideline file not found: {guideline_path}"
        )

    with open(guideline_path, "r", encoding="utf-8") as file:
        document = file.read()

    # FR-3.1
    chunks, chunk_lengths = split_into_chunks(document)

    print("\nFR-3.1 RESULTS")
    print("Total chunks:", len(chunks))

    for index, length in enumerate(chunk_lengths, start=1):
        print(f"Chunk {index}: {length} tokens")

    # FR-3.2
    embeddings = generate_embeddings(chunks, model)

    print("\nFR-3.2 RESULTS")
    print("Number of chunks:", len(chunks))
    print("Number of embeddings:", len(embeddings))
    print("Embedding shape:", embeddings.shape)

    assert len(embeddings) == len(chunks)

    # FR-3.3
    save_to_chromadb(chunks, embeddings, project_folder)

    print("\nFR-3.1, FR-3.2, and FR-3.3 completed successfully.")

if __name__ == "__main__":
    main()