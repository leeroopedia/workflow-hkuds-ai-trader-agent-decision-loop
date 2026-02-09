#!/usr/bin/env python3
"""
Run the AI Trader Agent Decision Loop.

Entry point that loads a JSON configuration file, instantiates the trading
agent, connects to MCP tool servers, and executes the decision loop for
each trading day in the configured date range.

Usage:
    python scripts/run_agent.py
    python scripts/run_agent.py --config config/default_config.json
    python scripts/run_agent.py --help

Environment variables:
    OPENAI_API_KEY     - LLM API key (required)
    OPENAI_API_BASE    - LLM API base URL
    INIT_DATE          - Override start date from config
    END_DATE           - Override end date from config
    RUNTIME_ENV_PATH   - Path to runtime env JSON file
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# Ensure project root is on sys.path
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.agent.base_agent import BaseAgent
from src.tools.general_tools import write_config_value

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


AGENT_REGISTRY = {
    "BaseAgent": {
        "module": "src.agent.base_agent",
        "class": "BaseAgent",
    },
}


def _get_agent_class(agent_type: str):
    """Dynamically import and return the agent class for *agent_type*."""
    if agent_type not in AGENT_REGISTRY:
        supported = ", ".join(AGENT_REGISTRY.keys())
        raise ValueError(f"Unsupported agent type: {agent_type}. Supported: {supported}")

    info = AGENT_REGISTRY[agent_type]
    import importlib

    module = importlib.import_module(info["module"])
    return getattr(module, info["class"])


def load_config(config_path: str) -> dict:
    """Load and return the JSON configuration file."""
    path = Path(config_path)
    if not path.exists():
        logger.error("Configuration file not found: %s", path)
        sys.exit(1)

    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)
    logger.info("Loaded configuration: %s", path)
    return config


async def main(config_path: str) -> None:
    """Main entry point: load config, create agent, run decision loop."""
    config = load_config(config_path)

    agent_type = config.get("agent_type", "BaseAgent")
    AgentClass = _get_agent_class(agent_type)

    market = config.get("market", "us")
    logger.info("Market: %s", market)

    # Date range
    init_date = os.getenv("INIT_DATE") or config["date_range"]["init_date"]
    end_date = os.getenv("END_DATE") or config["date_range"]["end_date"]

    # Validate dates
    fmt = "%Y-%m-%d"
    if datetime.strptime(init_date, fmt) > datetime.strptime(end_date, fmt):
        logger.error("INIT_DATE (%s) is after END_DATE (%s)", init_date, end_date)
        sys.exit(1)

    # Agent configuration
    agent_config = config.get("agent_config", {})
    log_config = config.get("log_config", {})
    log_path = log_config.get("log_path", "./data/agent_data")

    enabled_models = [m for m in config.get("models", []) if m.get("enabled", True)]
    if not enabled_models:
        logger.error("No enabled models found in configuration")
        sys.exit(1)

    logger.info(
        "Starting trading experiment | Agent: %s | Date range: %s to %s | Models: %s",
        agent_type,
        init_date,
        end_date,
        [m.get("name", m.get("signature")) for m in enabled_models],
    )

    for model_config in enabled_models:
        signature = model_config.get("signature")
        basemodel = model_config.get("basemodel")
        if not basemodel or not signature:
            logger.warning("Skipping model with missing basemodel/signature: %s", model_config)
            continue

        logger.info("Processing model: %s (signature: %s)", basemodel, signature)

        # Set runtime config
        write_config_value("SIGNATURE", signature)
        write_config_value("IF_TRADE", False)
        write_config_value("MARKET", market)
        write_config_value("LOG_PATH", log_path)

        agent = AgentClass(
            signature=signature,
            basemodel=basemodel,
            log_path=log_path,
            max_steps=agent_config.get("max_steps", 30),
            max_retries=agent_config.get("max_retries", 3),
            base_delay=agent_config.get("base_delay", 1.0),
            initial_cash=agent_config.get("initial_cash", 10000.0),
            init_date=init_date,
            market=market,
            verbose=agent_config.get("verbose", False),
            openai_base_url=model_config.get("openai_base_url"),
            openai_api_key=model_config.get("openai_api_key"),
        )

        await agent.initialize()
        await agent.run_date_range(init_date, end_date)

        summary = agent.get_position_summary()
        logger.info(
            "Model %s completed | Latest date: %s | Records: %s | Cash: %.2f",
            signature,
            summary.get("latest_date"),
            summary.get("total_records"),
            summary.get("positions", {}).get("CASH", 0),
        )

    logger.info("All models processing completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="config/default_config.json",
        help="Path to JSON configuration file (default: config/default_config.json)",
    )
    args = parser.parse_args()

    asyncio.run(main(args.config))
