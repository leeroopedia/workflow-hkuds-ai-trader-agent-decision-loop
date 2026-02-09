"""
BaseAgent - Core LLM trading agent with MCP tool integration.

Implements the full Agent Decision Loop:
1. Construct system prompt (per trading day)
2. Initialize a LangChain agent bound to MCP tools
3. Send the initial analysis query
4. Execute an iterative tool-call reasoning loop
5. Detect the finish signal
6. Record the trading outcome (trade or no-trade)
"""

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.globals import set_debug, set_verbose
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

from src.prompts.agent_prompt import STOP_SIGNAL, get_agent_system_prompt
from src.tools.general_tools import (
    extract_conversation,
    extract_tool_messages,
    get_config_value,
    write_config_value,
)
from src.tools.price_tools import (
    NASDAQ_100_SYMBOLS,
    SSE_50_SYMBOLS,
    add_no_trade_record,
    is_trading_day,
)

load_dotenv()

logger = logging.getLogger(__name__)


class DeepSeekChatOpenAI(ChatOpenAI):
    """ChatOpenAI wrapper for DeepSeek API compatibility.

    DeepSeek may return ``tool_calls.args`` as JSON strings instead of dicts.
    This subclass transparently fixes that format issue.
    """

    def _generate(self, messages: list, stop: Optional[list] = None, **kwargs):
        result = super()._generate(messages, stop, **kwargs)
        self._fix_tool_call_args(result)
        return result

    async def _agenerate(self, messages: list, stop: Optional[list] = None, **kwargs):
        result = await super()._agenerate(messages, stop, **kwargs)
        self._fix_tool_call_args(result)
        return result

    @staticmethod
    def _fix_tool_call_args(result: Any) -> None:
        """Parse stringified JSON args in tool calls."""
        for generation in result.generations:
            for gen in generation:
                if hasattr(gen, "message") and hasattr(gen.message, "additional_kwargs"):
                    tool_calls = gen.message.additional_kwargs.get("tool_calls")
                    if tool_calls:
                        for tc in tool_calls:
                            fn = tc.get("function", {})
                            args = fn.get("arguments")
                            if isinstance(args, str):
                                try:
                                    fn["arguments"] = json.loads(args)
                                except json.JSONDecodeError:
                                    pass


class BaseAgent:
    """Core trading agent that executes the Agent Decision Loop.

    For each trading day the agent:
    1. Builds a system prompt with live market data and positions.
    2. Creates a LangChain agent bound to MCP tool servers.
    3. Sends an initial query and enters a multi-step reasoning loop.
    4. Breaks when the LLM emits ``<FINISH_SIGNAL>`` or max steps are reached.
    5. Records whether a trade occurred (or appends a no-trade record).

    Args:
        signature: Unique agent identifier / model name.
        basemodel: LLM model identifier (e.g. ``"openai/gpt-4o"``).
        stock_symbols: Symbols to trade. Defaults per market.
        mcp_config: MCP server connection config dict.
        log_path: Base directory for logs and position data.
        max_steps: Maximum reasoning iterations per day.
        max_retries: Retry attempts for transient LLM failures.
        base_delay: Base backoff delay (seconds) between retries.
        openai_base_url: Override for LLM API base URL.
        openai_api_key: Override for LLM API key.
        initial_cash: Starting cash balance for new agents.
        init_date: Portfolio initialization date.
        market: ``"us"``, ``"cn"``, or ``"crypto"``.
        verbose: Enable LangChain debug logging.
    """

    DEFAULT_STOCK_SYMBOLS = NASDAQ_100_SYMBOLS

    def __init__(
        self,
        signature: str,
        basemodel: str,
        stock_symbols: Optional[List[str]] = None,
        mcp_config: Optional[Dict[str, Dict[str, Any]]] = None,
        log_path: Optional[str] = None,
        max_steps: int = 10,
        max_retries: int = 3,
        base_delay: float = 0.5,
        openai_base_url: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        initial_cash: float = 10000.0,
        init_date: str = "2025-10-01",
        market: str = "us",
        verbose: bool = False,
    ):
        self.signature = signature
        self.basemodel = basemodel
        self.market = market

        if stock_symbols is None:
            self.stock_symbols = SSE_50_SYMBOLS if market == "cn" else self.DEFAULT_STOCK_SYMBOLS
        else:
            self.stock_symbols = stock_symbols

        self.max_steps = max_steps
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.initial_cash = initial_cash
        self.init_date = init_date
        self.verbose = verbose

        self.mcp_config = mcp_config or self._get_default_mcp_config()

        self.base_log_path = log_path or "./data/agent_data"

        self.openai_base_url = openai_base_url or os.getenv("OPENAI_API_BASE")
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")

        # Initialized by initialize()
        self.client: Optional[MultiServerMCPClient] = None
        self.tools: Optional[List] = None
        self.model: Optional[ChatOpenAI] = None
        self.agent: Optional[Any] = None

        self.data_path = os.path.join(self.base_log_path, self.signature)
        self.position_file = os.path.join(self.data_path, "position", "position.jsonl")

    # ------------------------------------------------------------------
    # Configuration helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_default_mcp_config() -> Dict[str, Dict[str, Any]]:
        """Return the default MCP server configuration from environment."""
        return {
            "math": {
                "transport": "streamable_http",
                "url": f"http://localhost:{os.getenv('MATH_HTTP_PORT', '8000')}/mcp",
            },
            "stock_local": {
                "transport": "streamable_http",
                "url": f"http://localhost:{os.getenv('GETPRICE_HTTP_PORT', '8003')}/mcp",
            },
            "search": {
                "transport": "streamable_http",
                "url": f"http://localhost:{os.getenv('SEARCH_HTTP_PORT', '8004')}/mcp",
            },
            "trade": {
                "transport": "streamable_http",
                "url": f"http://localhost:{os.getenv('TRADE_HTTP_PORT', '8002')}/mcp",
            },
        }

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Initialize the MCP client connection and LLM model.

        Raises:
            ValueError: If no API key is configured.
            RuntimeError: If MCP client or model initialization fails.
        """
        logger.info("Initializing agent: %s", self.signature)

        if self.verbose:
            set_verbose(True)
            try:
                set_debug(True)
            except Exception:
                pass

        if not self.openai_api_key:
            raise ValueError(
                "OpenAI API key not set. Configure OPENAI_API_KEY in environment or config."
            )

        try:
            self.client = MultiServerMCPClient(self.mcp_config)
            self.tools = await self.client.get_tools()
            if not self.tools:
                logger.warning("No MCP tools loaded. MCP services may not be running.")
            else:
                logger.info("Loaded %d MCP tools", len(self.tools))
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize MCP client: {e}\n"
                "Ensure MCP services are running at the configured ports."
            ) from e

        try:
            model_cls = DeepSeekChatOpenAI if "deepseek" in self.basemodel.lower() else ChatOpenAI
            self.model = model_cls(
                model=self.basemodel,
                base_url=self.openai_base_url,
                api_key=self.openai_api_key,
                max_retries=3,
                timeout=30,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize AI model: {e}") from e

        logger.info("Agent %s initialization completed", self.signature)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _setup_logging(self, today_date: str) -> str:
        """Create and return the log file path for a trading day."""
        log_path = os.path.join(self.base_log_path, self.signature, "log", today_date)
        os.makedirs(log_path, exist_ok=True)
        return os.path.join(log_path, "log.jsonl")

    def _log_message(self, log_file: str, new_messages: Any) -> None:
        """Append messages to the day's JSONL log."""
        log_entry = {"signature": self.signature, "new_messages": new_messages}
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # Agent invocation
    # ------------------------------------------------------------------

    async def _ainvoke_with_retry(self, message: List[Dict[str, str]]) -> Any:
        """Call the LangChain agent with exponential-backoff retry.

        Args:
            message: Conversation messages list.

        Returns:
            Agent response dict.

        Raises:
            The last exception if all retries are exhausted.
        """
        for attempt in range(1, self.max_retries + 1):
            try:
                return await self.agent.ainvoke(
                    {"messages": message}, {"recursion_limit": 100}
                )
            except Exception as e:
                if attempt == self.max_retries:
                    raise
                wait = self.base_delay * attempt
                logger.warning(
                    "Attempt %d failed (%s), retrying in %.1fs...", attempt, e, wait
                )
                await asyncio.sleep(wait)

    # ------------------------------------------------------------------
    # Core decision loop
    # ------------------------------------------------------------------

    async def run_trading_session(self, today_date: str) -> None:
        """Execute the agent decision loop for a single trading day.

        Steps:
            1. Build system prompt with today's market context.
            2. Create LangChain agent with MCP tools.
            3. Send initial analysis query.
            4. Loop: invoke agent -> check finish signal -> extract tool
               results -> feed back.
            5. Record trading outcome.

        Args:
            today_date: Trading date ``YYYY-MM-DD``.
        """
        logger.info("Starting trading session: %s", today_date)

        log_file = self._setup_logging(today_date)
        write_config_value("LOG_FILE", log_file)

        # Step 1 & 2: Build prompt and create agent
        system_prompt = get_agent_system_prompt(
            today_date, self.signature, self.market, self.stock_symbols
        )
        self.agent = create_agent(
            self.model, tools=self.tools, system_prompt=system_prompt
        )

        # Step 3: Initial query
        user_query = [
            {"role": "user", "content": f"Please analyze and update today's ({today_date}) positions."}
        ]
        message = user_query.copy()
        self._log_message(log_file, user_query)

        # Step 4: Tool call loop
        current_step = 0
        while current_step < self.max_steps:
            current_step += 1
            logger.info("Step %d/%d", current_step, self.max_steps)

            try:
                response = await self._ainvoke_with_retry(message)
                agent_response = extract_conversation(response, "final")

                # Step 5: Check finish signal
                if agent_response and STOP_SIGNAL in agent_response:
                    logger.info("Received finish signal, session ended")
                    self._log_message(log_file, [{"role": "assistant", "content": agent_response}])
                    break

                tool_msgs = extract_tool_messages(response)
                tool_response = "\n".join(
                    getattr(msg, "content", "") or "" for msg in tool_msgs
                )

                new_messages = [
                    {"role": "assistant", "content": agent_response or ""},
                    {"role": "user", "content": f"Tool results: {tool_response}"},
                ]
                message.extend(new_messages)

                self._log_message(log_file, new_messages[0])
                self._log_message(log_file, new_messages[1])

            except Exception as e:
                logger.error("Trading session error: %s", e)
                raise

        # Step 6: Record outcome
        await self._handle_trading_result(today_date)

    async def _handle_trading_result(self, today_date: str) -> None:
        """Record whether a trade was executed during the session."""
        if_trade = get_config_value("IF_TRADE")
        if if_trade:
            write_config_value("IF_TRADE", False)
            logger.info("Trading completed for %s", today_date)
        else:
            logger.info("No trades executed, carrying positions forward")
            add_no_trade_record(today_date, self.signature)
            write_config_value("IF_TRADE", False)

    # ------------------------------------------------------------------
    # Registration & date range execution
    # ------------------------------------------------------------------

    def register_agent(self) -> None:
        """Create initial position file with starting cash balance."""
        if os.path.exists(self.position_file):
            logger.info("Position file already exists, skipping registration")
            return

        position_dir = os.path.join(self.data_path, "position")
        os.makedirs(position_dir, exist_ok=True)

        init_position = {symbol: 0 for symbol in self.stock_symbols}
        init_position["CASH"] = self.initial_cash

        with open(self.position_file, "w") as f:
            f.write(
                json.dumps({"date": self.init_date, "id": 0, "positions": init_position}) + "\n"
            )
        logger.info(
            "Agent %s registered with $%.2f initial cash and %d symbols",
            self.signature, self.initial_cash, len(self.stock_symbols),
        )

    def get_trading_dates(self, init_date: str, end_date: str) -> List[str]:
        """Return the list of trading dates in the given range.

        Reads the position file to skip already-processed dates, and validates
        each candidate date against the merged price file.

        Args:
            init_date: Range start (``YYYY-MM-DD``).
            end_date: Range end (``YYYY-MM-DD``).

        Returns:
            Sorted list of date strings to process.
        """
        max_date = None

        if not os.path.exists(self.position_file):
            self.register_agent()
            max_date = init_date
        else:
            with open(self.position_file, "r") as f:
                for line in f:
                    doc = json.loads(line)
                    current = doc["date"]
                    if max_date is None or datetime.strptime(current, "%Y-%m-%d") > datetime.strptime(
                        max_date, "%Y-%m-%d"
                    ):
                        max_date = current

        max_date_obj = datetime.strptime(max_date, "%Y-%m-%d")
        end_date_obj = datetime.strptime(end_date, "%Y-%m-%d")

        if end_date_obj <= max_date_obj:
            return []

        trading_dates = []
        current_date = max_date_obj + timedelta(days=1)
        while current_date <= end_date_obj:
            date_str = current_date.strftime("%Y-%m-%d")
            if is_trading_day(date_str, market=self.market):
                trading_dates.append(date_str)
            current_date += timedelta(days=1)

        return trading_dates

    async def run_date_range(self, init_date: str, end_date: str) -> None:
        """Run the decision loop for every trading day in a date range.

        Args:
            init_date: Start date.
            end_date: End date.
        """
        logger.info("Running date range: %s to %s", init_date, end_date)

        trading_dates = self.get_trading_dates(init_date, end_date)
        if not trading_dates:
            logger.info("No trading days to process")
            return

        logger.info("Trading days to process: %s", trading_dates)

        for date in trading_dates:
            write_config_value("TODAY_DATE", date)
            write_config_value("SIGNATURE", self.signature)

            for attempt in range(1, self.max_retries + 1):
                try:
                    await self.run_trading_session(date)
                    break
                except Exception as e:
                    if attempt == self.max_retries:
                        logger.error("All retries failed for %s on %s", self.signature, date)
                        raise
                    wait = self.base_delay * attempt
                    logger.warning("Attempt %d failed for %s, retrying...", attempt, date)
                    await asyncio.sleep(wait)

        logger.info("Agent %s processing completed", self.signature)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def get_position_summary(self) -> Dict[str, Any]:
        """Return a summary of the agent's current portfolio state."""
        if not os.path.exists(self.position_file):
            return {"error": "Position file does not exist"}

        positions = []
        with open(self.position_file, "r") as f:
            for line in f:
                positions.append(json.loads(line))

        if not positions:
            return {"error": "No position records"}

        latest = positions[-1]
        return {
            "signature": self.signature,
            "latest_date": latest.get("date"),
            "positions": latest.get("positions", {}),
            "total_records": len(positions),
        }

    def __str__(self) -> str:
        return (
            f"BaseAgent(signature='{self.signature}', "
            f"basemodel='{self.basemodel}', "
            f"stocks={len(self.stock_symbols)})"
        )

    def __repr__(self) -> str:
        return self.__str__()
