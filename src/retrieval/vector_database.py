import json
import numpy as np

from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"

EMBEDDINGS_FILE = (
    EMBEDDINGS_DIR / "document_embeddings.npy"
)

METADATA_FILE = (
    EMBEDDINGS_DIR / "document_metadata.json"
)

DB_PATH = PROJECT_ROOT / "vector_database"


# ==========================================
# 2. DATABASE CONFIGURATION
# ==========================================

COLLECTION_NAME = "engineering_knowledge"

VECTOR_SIZE = 384

BATCH_SIZE = 256


# ==========================================
# 3. LOAD EMBEDDINGS AND METADATA
# ==========================================

def load_data():

    print("\nLoading embeddings and metadata...")

    embeddings = np.load(EMBEDDINGS_FILE)

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    print("Embeddings shape:", embeddings.shape)

    print("Metadata records:", len(metadata))

    # Validate data alignment

    if len(embeddings) != len(metadata):
        raise ValueError(
            "Number of embeddings does not match metadata records."
        )

    if embeddings.ndim != 2 or embeddings.shape[1] != VECTOR_SIZE:
        raise ValueError(
            f"Expected vectors with {VECTOR_SIZE} dimensions."
        )

    return embeddings, metadata


# ==========================================
# 4. CONNECT TO QDRANT
# ==========================================

def connect_to_database():

    print("\nConnecting to Qdrant...")

    DB_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    client = QdrantClient(
        path=str(DB_PATH)
    )

    print("Qdrant connection successful!")

    return client


# ==========================================
# 5. CREATE COLLECTION
# ==========================================

def create_collection(client):

    # Rebuild the collection when this script runs.
    # This removes the old collection, not your source files.

    if client.collection_exists(COLLECTION_NAME):

        print("\nExisting collection found. Rebuilding...")

        client.delete_collection(
            collection_name=COLLECTION_NAME
        )

    client.create_collection(

        collection_name=COLLECTION_NAME,

        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )

    print("Collection created:", COLLECTION_NAME)


# ==========================================
# 6. INSERT VECTORS INTO QDRANT
# ==========================================

def insert_vectors(client, embeddings, metadata):

    print("\nInserting vectors into Qdrant...")

    total_vectors = len(embeddings)

    for start in range(0, total_vectors, BATCH_SIZE):

        end = min(
            start + BATCH_SIZE,
            total_vectors
        )

        points = []

        for index in range(start, end):

            point = PointStruct(

                id=index,

                vector=embeddings[index].tolist(),

                payload=metadata[index]

            )

            points.append(point)

        client.upsert(

            collection_name=COLLECTION_NAME,

            points=points,

            wait=True
        )

        print(
            f"Inserted {end}/{total_vectors} vectors"
        )

    print("\nVector insertion completed!")


# ==========================================
# 7. VERIFY DATABASE
# ==========================================

def verify_database(client):

    collection_info = client.get_collection(
        collection_name=COLLECTION_NAME
    )

    print("\n===================================")
    print("QDRANT DATABASE VERIFICATION")
    print("===================================")

    print("Collection:", COLLECTION_NAME)

    print("Stored vectors:", collection_info.points_count)

    print("Expected dimensions:", VECTOR_SIZE)

    print("Database path:", DB_PATH)


# ==========================================
# 8. MAIN PIPELINE
# ==========================================

def main():

    print("\n===================================")
    print("ENGINEERING RAG VECTOR DATABASE")
    print("===================================")

    embeddings, metadata = load_data()

    client = connect_to_database()

    try:

        create_collection(client)

        insert_vectors(
            client,
            embeddings,
            metadata
        )

        verify_database(client)

    finally:

        client.close()

    print("\nVECTOR DATABASE CREATED SUCCESSFULLY!")


if __name__ == "__main__":

    main()