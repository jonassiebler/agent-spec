# Copyright © 2026 Oracle and/or its affiliates.
#
# This software is under the Apache License 2.0
# (LICENSE-APACHE or http://www.apache.org/licenses/LICENSE-2.0) or Universal Permissive License
# (UPL) 1.0 (LICENSE-UPL or https://oss.oracle.com/licenses/upl), at your option.

# mypy: ignore-errors

"""Unit tests for DatabricksConfig LLM configuration."""

import yaml

from pyagentspec import Agent
from pyagentspec.llms import DatabricksConfig
from pyagentspec.property import StringProperty
from pyagentspec.serialization import AgentSpecDeserializer, AgentSpecSerializer
from pyagentspec.tools import ServerTool


# ---------------------------------------------------------------------------
# Serialization round-trip
# ---------------------------------------------------------------------------


def test_databricks_config_serializes_to_yaml() -> None:
    """DatabricksConfig can be serialized to YAML and the component_type is preserved."""
    config = DatabricksConfig(
        name="databricks-llama",
        endpoint="https://my-workspace.cloud.databricks.com/serving-endpoints/llama-3",
        model_id="llama-3",
    )
    serializer = AgentSpecSerializer()
    yaml_str = serializer.to_yaml(config)
    data = yaml.safe_load(yaml_str)
    assert data["component_type"] == "DatabricksConfig"
    assert data["endpoint"] == "https://my-workspace.cloud.databricks.com/serving-endpoints/llama-3"
    assert data["model_id"] == "llama-3"


def test_databricks_config_round_trip_from_yaml() -> None:
    """DatabricksConfig can be deserialized from YAML back to the correct type."""
    config = DatabricksConfig(
        name="databricks-llama",
        endpoint="https://my-workspace.cloud.databricks.com/serving-endpoints/llama-3",
        model_id="llama-3",
    )
    serializer = AgentSpecSerializer()
    yaml_str = serializer.to_yaml(config)
    restored = AgentSpecDeserializer().from_yaml(yaml_str)
    assert isinstance(restored, DatabricksConfig)
    assert restored.endpoint == config.endpoint
    assert restored.model_id == config.model_id


def test_databricks_config_api_key_excluded_from_yaml() -> None:
    """When api_key is set, its value must be replaced by a reference in YAML."""
    config = DatabricksConfig(
        name="databricks-llama",
        endpoint="https://my-workspace.cloud.databricks.com/serving-endpoints/llama-3",
        model_id="llama-3",
        api_key="dapi-secret-token",
    )
    serializer = AgentSpecSerializer()
    yaml_str = serializer.to_yaml(config)
    # The raw secret value must not appear in the serialized form
    assert "dapi-secret-token" not in yaml_str


# ---------------------------------------------------------------------------
# Agent with DatabricksConfig
# ---------------------------------------------------------------------------


def test_agent_with_databricks_config_serializes() -> None:
    """An Agent referencing a DatabricksConfig round-trips through YAML."""
    agent = Agent(
        name="databricks-agent",
        description="Agent using Databricks",
        llm_config=DatabricksConfig(
            name="databricks-llama",
            endpoint="https://my-workspace.cloud.databricks.com/serving-endpoints/llama-3",
            model_id="llama-3",
        ),
        tools=[
            ServerTool(
                name="greet",
                inputs=[],
                outputs=[StringProperty(title="greeting")],
            )
        ],
        system_prompt="You are a helpful assistant.",
    )
    serializer = AgentSpecSerializer()
    yaml_str = serializer.to_yaml(agent)
    data = yaml.safe_load(yaml_str)
    assert data["component_type"] == "Agent"
    assert data["llm_config"]["component_type"] == "DatabricksConfig"


# ---------------------------------------------------------------------------
# LangGraph: AgentSpec → LangGraph conversion
# ---------------------------------------------------------------------------


def test_databricks_config_converts_to_langgraph() -> None:
    """DatabricksConfig is converted to a ChatDatabricks instance by AgentSpecLoader."""
    pytest = __import__("pytest")

    try:
        from databricks_langchain import ChatDatabricks  # noqa: F401
    except ImportError:
        pytest.skip("databricks-langchain is not installed")

    from pyagentspec.adapters.langgraph import AgentSpecLoader

    agent = Agent(
        name="databricks-agent",
        description="Agent using Databricks",
        llm_config=DatabricksConfig(
            name="databricks-llama",
            endpoint="https://my-workspace.cloud.databricks.com/serving-endpoints/llama-3",
            model_id="llama-3",
        ),
        tools=[
            ServerTool(
                name="mock_tool",
                inputs=[],
                outputs=[StringProperty(title="result")],
            )
        ],
        system_prompt="Use tools to solve tasks.",
    )

    def mock_tool() -> str:
        """Mocked tool"""
        return "hello"

    serializer = AgentSpecSerializer()
    yaml_str = serializer.to_yaml(agent)

    loader = AgentSpecLoader(tool_registry={"mock_tool": mock_tool})
    langgraph_agent = loader.load_yaml(yaml_str)
    # If we get here without error, the conversion succeeded
    assert langgraph_agent is not None


# ---------------------------------------------------------------------------
# LangGraph: LangGraph → AgentSpec reverse conversion
# ---------------------------------------------------------------------------


def test_chat_databricks_converts_to_agentspec() -> None:
    """A ChatDatabricks model can be reverse-converted to a DatabricksConfig."""
    pytest = __import__("pytest")

    try:
        from databricks_langchain import ChatDatabricks
    except ImportError:
        pytest.skip("databricks-langchain is not installed")

    from langchain.agents import create_agent

    from pyagentspec.adapters.langgraph import AgentSpecExporter

    model = ChatDatabricks(
        endpoint="https://my-workspace.cloud.databricks.com/serving-endpoints/llama-3",
    )

    def mock_tool() -> str:
        """Mocked tool"""
        return "hello"

    agent = create_agent(
        name="databricks_assistant",
        model=model,
        system_prompt="You are a helpful assistant.",
        tools=[mock_tool],
    )

    exporter = AgentSpecExporter()
    yaml_str = exporter.to_yaml(agent)
    data = yaml.safe_load(yaml_str)
    assert data["llm_config"]["component_type"] == "DatabricksConfig"
