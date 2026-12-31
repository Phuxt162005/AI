
import pytest

from llmops import PromptVersionRegistry


@pytest.fixture
def registry(tmp_path):
    return PromptVersionRegistry(tmp_path / "prompt_registry.json")


def test_create_first_prompt_version(registry):
    prompt = registry.create_version(
        "chat.system",
        "Chat System Prompt",
        "Hello {{user_name}}",
    )
    assert prompt.version == 1
    assert prompt.variables == ("user_name",)
    assert registry.get_active_version("chat.system").version == 1


def test_create_multiple_versions(registry):
    first = registry.create_version("chat.system", "Chat System", "Hello")
    second = registry.create_version("chat.system", "Chat System", "Hello again")

    assert first.version == 1
    assert second.version == 2
    assert len(registry.list_versions("chat.system")) == 2


def test_versions_are_preserved(registry):
    first = registry.create_version(
        "chat.system", "Chat System", "Hello {{name}}"
    )
    registry.create_version(
        "chat.system", "Chat System", "Welcome {{name}}"
    )

    assert registry.get_version("chat.system", 1).template == "Hello {{name}}"
    assert registry.get_version("chat.system", 2).template == "Welcome {{name}}"
    assert first.version == 1


def test_active_version_can_be_changed(registry):
    registry.create_version("chat.system", "Chat System", "Version 1")
    registry.create_version("chat.system", "Chat System", "Version 2")

    active = registry.set_active_version("chat.system", 1)

    assert active.version == 1
    assert registry.get_active_version("chat.system").template == "Version 1"


def test_create_version_without_activating(registry):
    registry.create_version("chat.system", "Chat System", "Version 1")
    second = registry.create_version(
        "chat.system", "Chat System", "Version 2", activate=False
    )

    assert second.version == 2
    assert registry.get_active_version("chat.system").version == 1


def test_render_active_version(registry):
    registry.create_version(
        "chat.system",
        "Chat System",
        "Hello {{user_name}}, welcome to {{project_name}}.",
    )

    result = registry.render(
        "chat.system",
        {"user_name": "Alex", "project_name": "ProjectAI"},
    )

    assert result == "Hello Alex, welcome to ProjectAI."


def test_render_specific_version(registry):
    registry.create_version(
        "chat.system", "Chat System", "Hello {{name}}"
    )
    registry.create_version(
        "chat.system", "Chat System", "Welcome {{name}}"
    )

    result = registry.render("chat.system", {"name": "Alex"}, version=1)

    assert result == "Hello Alex"


def test_render_missing_variable(registry):
    registry.create_version(
        "chat.system", "Chat System", "Hello {{name}}"
    )

    with pytest.raises(ValueError, match="Missing prompt variables"):
        registry.render("chat.system", {})


def test_render_unexpected_variable(registry):
    registry.create_version(
        "chat.system", "Chat System", "Hello {{name}}"
    )

    with pytest.raises(ValueError, match="Unexpected prompt variables"):
        registry.render("chat.system", {"name": "Alex", "age": 20})


def test_declared_variables_must_match_template(registry):
    with pytest.raises(ValueError):
        registry.create_version(
            "chat.system",
            "Chat System",
            "Hello {{name}}",
            variables=["user_name"],
        )


def test_prompt_name_cannot_change(registry):
    registry.create_version("chat.system", "Chat System", "Version 1")

    with pytest.raises(ValueError):
        registry.create_version(
            "chat.system", "Different Name", "Version 2"
        )


def test_registry_persistence(tmp_path):
    path = tmp_path / "prompt_registry.json"
    first_registry = PromptVersionRegistry(path)
    first_registry.create_version(
        "chat.system", "Chat System", "Hello {{name}}"
    )

    second_registry = PromptVersionRegistry(path)

    assert second_registry.get_active_version(
        "chat.system"
    ).template == "Hello {{name}}"


def test_unknown_prompt_version(registry):
    with pytest.raises(KeyError):
        registry.get_version("unknown", 1)


def test_prompt_without_active_version(registry):
    registry.create_version(
        "chat.system",
        "Chat System",
        "Draft version",
        activate=False,
    )

    with pytest.raises(ValueError, match="no active version"):
        registry.get_active_version("chat.system")


def test_invalid_prompt_template(registry):
    with pytest.raises(ValueError):
        registry.create_version("chat.system", "Chat System", "   ")


def test_invalid_version_number(registry):
    with pytest.raises(ValueError):
        registry.get_version("chat.system", 0)
