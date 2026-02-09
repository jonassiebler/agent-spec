# Copyright © 2025, 2026 Oracle and/or its affiliates.
#
# This software is under the Apache License 2.0
# (LICENSE-APACHE or http://www.apache.org/licenses/LICENSE-2.0) or Universal Permissive License
# (UPL) 1.0 (LICENSE-UPL or https://oss.oracle.com/licenses/upl), at your option.

"""Defines the class for configuring how to connect to a LLM hosted on Databricks."""

from typing import Optional

from pyagentspec.llms.llmconfig import LlmConfig
from pyagentspec.sensitive_field import SensitiveField


class DatabricksConfig(LlmConfig):
    """
    Class to configure a connection to a Databricks-hosted LLM.

    Requires to specify the endpoint of the Databricks workspace
    and the identity of the model to use.
    """

    endpoint: str
    """URL of the Databricks workspace (e.g. ``https://<workspace>.cloud.databricks.com``)"""

    model_id: str
    """ID of the model serving endpoint to use"""

    api_key: SensitiveField[Optional[str]] = None
    """An optional API KEY (Databricks personal access token). If specified, the value
       will be excluded and replaced by a reference when exporting the configuration."""
