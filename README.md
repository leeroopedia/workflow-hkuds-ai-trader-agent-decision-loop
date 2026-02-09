# AI Trader Agent Decision Loop

> The core LLM reasoning loop where an autonomous trading agent receives market context, invokes tools to gather information and execute trades, and produces a trading decision for each simulated day.

## Overview

### What is this?

This workflow implements the inner decision-making loop of an AI-powered stock trading agent. For each simulated trading day, a large language model (LLM) receives a portfolio snapshot and live market prices, then reasons through a series of tool calls -- looking up prices, reading news, performing calculations, and executing buy/sell orders -- before signaling that it has finished for the day.

### Why use this?

Building an autonomous trading agent requires coordinating an LLM with external tools, managing multi-turn conversations, handling retries, and maintaining a persistent portfolio state across days. This workflow packages all of that into a clean, configurable loop so you can focus on prompt engineering, model selection, and strategy rather than plumbing.

### When to use this?

Use this workflow when you want to:

- Backtest an LLM-based trading strategy over a date range
- Compare how different LLMs (GPT-4o, Claude, DeepSeek, Gemini) make trading decisions
- Experiment with system prompts and tool configurations for autonomous agents
- Study LLM reasoning behavior in a structured, tool-augmented environment

**Example use cases:**
- Run a GPT-4o agent across 30 days of NASDAQ-100 trading and review its decisions
- Compare Claude vs. DeepSeek trading performance on the same price data
- Add a custom MCP tool (e.g., technical indicators) and observe how the agent uses it

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI-compatible LLM API key (OpenAI, Anthropic via LiteLLM, DeepSeek, etc.)
- Running MCP tool servers (from the [AI-Trader](https://github.com/HKUDS/AI-Trader) project)
- Price data in `data/merged.jsonl` format (see AI-Trader data pipeline)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-hkuds-ai-trader-agent-decision-loop.git
cd workflow-hkuds-ai-trader-agent-decision-loop
pip install -r requirements.txt
```

### Environment Setup

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=your-api-key-here
OPENAI_API_BASE=https://api.openai.com/v1    # or your LiteLLM proxy

# MCP tool server ports (match your AI-Trader setup)
MATH_HTTP_PORT=8000
TRADE_HTTP_PORT=8002
GETPRICE_HTTP_PORT=8003
SEARCH_HTTP_PORT=8004
```

### Basic Usage

```bash
# Run with default configuration
python scripts/run_agent.py

# Run with a custom config
python scripts/run_agent.py --config config/default_config.json

# Check an agent's portfolio after a run
python scripts/show_positions.py --signature gpt-4o
```

---

## Project Structure

```
workflow-hkuds-ai-trader-agent-decision-loop/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default_config.json        # Model selection, date range, agent parameters
├── src/
│   ├── __init__.py
│   ├── agent/
│   │   ├── __init__.py
│   │   └── base_agent.py          # BaseAgent: core decision loop implementation
│   ├── prompts/
│   │   ├── __init__.py
│   │   └── agent_prompt.py        # System prompt builder with market context injection
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── general_tools.py       # Runtime config, conversation extraction
│   │   └── price_tools.py         # Price lookups, position management, trading days
│   └── mcp/
│       ├── __init__.py
│       └── tool_servers.py        # MCP tool server documentation and config helper
└── scripts/
    ├── run_agent.py               # Main entry point
    └── show_positions.py          # Portfolio viewer utility
```

**Why this structure?**

This is an autonomous agent / inference workflow, not a training pipeline. The structure separates concerns by responsibility:

- **`src/agent/`** -- The agent class containing the decision loop (initialization, reasoning, retry logic)
- **`src/prompts/`** -- Prompt construction, isolated so you can swap or customize prompts without touching agent code
- **`src/tools/`** -- Utility functions for price data and runtime config that the agent and prompts depend on
- **`src/mcp/`** -- Documentation and config helpers for the external MCP tool servers
- **`scripts/`** -- Executable entry points that wire everything together
- **`config/`** -- JSON configuration for model selection and parameters

---

## Configuration

Edit `config/default_config.json` to customize your run.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `agent_type` | Agent class to use | `"BaseAgent"` |
| `market` | Market type: `"us"`, `"cn"`, or `"crypto"` | `"us"` |
| `date_range.init_date` | Backtest start date | `"2025-10-01"` |
| `date_range.end_date` | Backtest end date | `"2025-10-21"` |
| `models[].basemodel` | LLM model identifier (LiteLLM format) | `"openai/gpt-4o"` |
| `models[].signature` | Unique name for this agent's data folder | `"gpt-4o"` |
| `models[].enabled` | Include this model in the run | `true` |
| `agent_config.max_steps` | Max reasoning iterations per day | `30` |
| `agent_config.max_retries` | Retry attempts for LLM API failures | `3` |
| `agent_config.initial_cash` | Starting portfolio cash balance | `10000.0` |
| `agent_config.verbose` | Enable LangChain debug logging | `false` |
| `log_config.log_path` | Directory for position and log files | `"./data/agent_data"` |

### Multiple Models

Enable multiple models in the config to run them sequentially:

```json
{
  "models": [
    {"name": "gpt-4o", "basemodel": "openai/gpt-4o", "signature": "gpt-4o", "enabled": true},
    {"name": "claude-3.7", "basemodel": "anthropic/claude-3.7-sonnet", "signature": "claude-3.7", "enabled": true}
  ]
}
```

---

## Detailed Usage

### The Decision Loop (Step by Step)

Each trading day executes the following loop:

1. **Construct System Prompt** -- The agent receives a prompt containing the current date, portfolio positions, yesterday's closing prices, and today's opening prices. This is rebuilt daily.

2. **Initialize LangChain Agent** -- A fresh LangChain agent is created, binding the LLM to MCP tools (price lookup, news search, buy/sell execution, math).

3. **Send Initial Query** -- The message *"Please analyze and update today's positions"* kicks off reasoning.

4. **Tool Call Loop** -- The agent alternates between LLM reasoning and tool execution. It may look up prices, search news, perform calculations, and execute trades. Tool results are fed back as conversation context.

5. **Detect Finish Signal** -- When the agent outputs `<FINISH_SIGNAL>`, the loop terminates. If `max_steps` is reached first, the loop also ends.

6. **Record Outcome** -- If trades were executed (tracked via the `IF_TRADE` runtime flag), the session is marked complete. If no trades occurred, a no-trade record is appended to `position.jsonl` to maintain continuous history.

### MCP Tool Servers

The agent requires running MCP tool servers. These are provided by the upstream [AI-Trader](https://github.com/HKUDS/AI-Trader) project:

| Server | Port | Purpose |
|--------|------|---------|
| Math | 8000 | Basic arithmetic |
| Trade | 8002 | Buy/sell execution |
| Price | 8003 | Local price lookup (with date masking) |
| Search | 8004 | News and sentiment retrieval |

Start them before running the agent:

```bash
# From the AI-Trader repository
python agent_tools/start_mcp_services.py
```

### Environment Variable Overrides

| Variable | Description |
|----------|-------------|
| `INIT_DATE` | Override config start date |
| `END_DATE` | Override config end date |
| `OPENAI_API_KEY` | LLM API key |
| `OPENAI_API_BASE` | LLM API base URL |
| `RUNTIME_ENV_PATH` | Path to runtime config JSON |

---

## References

- [AI-Trader](https://github.com/HKUDS/AI-Trader) -- Original implementation by HKUDS
- [LangChain Agents](https://python.langchain.com/docs/modules/agents/) -- Agent framework documentation
- [Model Context Protocol](https://modelcontextprotocol.io/) -- MCP specification

---

## License

This project is based on the [AI-Trader](https://github.com/HKUDS/AI-Trader) project by HKUDS. Please refer to the original repository for license terms.
