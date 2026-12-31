
import pytest

from llmops import (
    EmbeddingConfiguration,
    RetrievalConfiguration,
    RAGOpsRegistry,
)


@pytest.fixture
def registry(tmp_path):
    return RAGOpsRegistry(tmp_path / "rag_registry.json")


@pytest.fixture
def embedding():
    return EmbeddingConfiguration(
        model_name="simple-hash-embedding",
        dimension=64,
    )


def test_embedding_configuration_validation(embedding):
    embedding.validate()


def test_invalid_embedding_dimension():
    with pytest.raises(ValueError):
        EmbeddingConfiguration("model-a", 0).validate()


def test_retrieval_configuration_validation():
    RetrievalConfiguration(
        top_k=5,
        similarity_threshold=0.7,
        search_strategy="similarity",
    ).validate()


def test_invalid_retrieval_top_k():
    with pytest.raises(ValueError):
        RetrievalConfiguration(top_k=0).validate()


def test_invalid_similarity_threshold():
    with pytest.raises(ValueError):
        RetrievalConfiguration(similarity_threshold=1.5).validate()


def test_invalid_search_strategy():
    with pytest.raises(ValueError):
        RetrievalConfiguration(search_strategy="unknown").validate()


def test_create_index_version(registry, embedding):
    index = registry.create_index_version(
        index_id="knowledge-base",
        dataset_name="project-documents",
        dataset_version="1.0",
        embedding_configuration=embedding,
    )

    assert index.version == 1
    assert index.status == "building"
    assert index.dataset_version == "1.0"
    assert index.embedding_configuration["dimension"] == 64


def test_index_versions_increment(registry, embedding):
    first = registry.create_index_version(
        index_id="knowledge-base",
        dataset_name="documents",
        dataset_version="1.0",
        embedding_configuration=embedding,
    )
    second = registry.create_index_version(
        index_id="knowledge-base",
        dataset_name="documents",
        dataset_version="2.0",
        embedding_configuration=embedding,
    )

    assert first.version == 1
    assert second.version == 2


def test_update_index_to_ready(registry, embedding):
    index = registry.create_index_version(
        index_id="knowledge-base",
        dataset_name="documents",
        dataset_version="1.0",
        embedding_configuration=embedding,
    )

    updated = registry.update_index_status(
        index.index_id,
        index.version,
        "ready",
        record_count=250,
    )

    assert updated.status == "ready"
    assert updated.record_count == 250


def test_update_index_to_failed(registry, embedding):
    index = registry.create_index_version(
        index_id="knowledge-base",
        dataset_name="documents",
        dataset_version="1.0",
        embedding_configuration=embedding,
    )

    failed = registry.update_index_status(
        index.index_id,
        index.version,
        "failed",
        error="Embedding generation failed",
    )

    assert failed.status == "failed"
    assert failed.error == "Embedding generation failed"


def test_archive_index(registry, embedding):
    index = registry.create_index_version(
        index_id="knowledge-base",
        dataset_name="documents",
        dataset_version="1.0",
        embedding_configuration=embedding,
    )

    archived = registry.update_index_status(
        index.index_id,
        index.version,
        "archived",
    )

    assert archived.status == "archived"


def test_cannot_update_archived_index(registry, embedding):
    index = registry.create_index_version(
        index_id="knowledge-base",
        dataset_name="documents",
        dataset_version="1.0",
        embedding_configuration=embedding,
    )
    registry.update_index_status(index.index_id, index.version, "archived")

    with pytest.raises(ValueError):
        registry.update_index_status(index.index_id, index.version, "ready")


def test_cannot_return_ready_index_to_building(registry, embedding):
    index = registry.create_index_version(
        index_id="knowledge-base",
        dataset_name="documents",
        dataset_version="1.0",
        embedding_configuration=embedding,
    )
    registry.update_index_status(index.index_id, index.version, "ready")

    with pytest.raises(ValueError):
        registry.update_index_status(index.index_id, index.version, "building")


def test_get_index_version(registry, embedding):
    index = registry.create_index_version(
        index_id="knowledge-base",
        dataset_name="documents",
        dataset_version="1.0",
        embedding_configuration=embedding,
    )

    restored = registry.get_index_version("knowledge-base", 1)

    assert restored == index


def test_list_index_versions(registry, embedding):
    for version in ("1.0", "2.0", "3.0"):
        registry.create_index_version(
            index_id="knowledge-base",
            dataset_name="documents",
            dataset_version=version,
            embedding_configuration=embedding,
        )

    versions = registry.list_index_versions("knowledge-base")

    assert [item.version for item in versions] == [1, 2, 3]


def test_registry_persistence(tmp_path, embedding):
    path = tmp_path / "rag_registry.json"
    first = RAGOpsRegistry(path)
    first.create_index_version(
        index_id="knowledge-base",
        dataset_name="documents",
        dataset_version="1.0",
        embedding_configuration=embedding,
    )

    second = RAGOpsRegistry(path)

    assert second.get_index_version("knowledge-base", 1).status == "building"


def test_unknown_index(registry):
    with pytest.raises(KeyError):
        registry.get_index_version("unknown", 1)


def test_invalid_record_count(registry, embedding):
    index = registry.create_index_version(
        index_id="knowledge-base",
        dataset_name="documents",
        dataset_version="1.0",
        embedding_configuration=embedding,
    )

    with pytest.raises(ValueError):
        registry.update_index_status(
            index.index_id,
            index.version,
            "ready",
            record_count=-1,
        )
