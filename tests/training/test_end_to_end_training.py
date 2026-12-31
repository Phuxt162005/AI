from examples.training_end_to_end import run_training_demo

def test_end_to_end_training_learns_and_registers_model(tmp_path):
    result = run_training_demo(tmp_path)

    assert result["epochs_completed"] > 0
    assert result["best_epoch"] is not None

    assert (
        result["last_epoch_training_loss"]
        < result["first_epoch_training_loss"]
    )

    assert result["test_mse"] < 0.1
    assert result["test_mae"] >= 0.0

    assert result["checkpoint_path"]
    assert result["registry_path"]

    assert (tmp_path / "registry.json").exists()
    assert (tmp_path / "checkpoints").exists()

    from training.model_loader import ModelLoader
    from training.registry import TrainingRegistry
    from training.checkpoint import CheckpointManager

    registry = TrainingRegistry(tmp_path / "registry.json")
    checkpoint_manager = CheckpointManager(
        tmp_path / "checkpoints"
    )

    loader = ModelLoader(
        registry=registry,
        checkpoint_manager=checkpoint_manager,
    )

    loaded_model = loader.load_model(result["model_version"])

    assert loaded_model is not None
    assert callable(loaded_model.predict)
    assert callable(loaded_model.parameters)
    assert len(loaded_model.parameters()) > 0