"""
System prompt construction for the LLM trading agent.

Builds a per-day system prompt that injects:
- Current date
- Portfolio positions (shares held + cash)
- Yesterday's closing (sell) prices for held assets
- Today's opening (buy) prices
- The finish signal token that terminates the reasoning loop
"""

from typing import List, Optional

from src.tools.price_tools import (
    NASDAQ_100_SYMBOLS,
    SSE_50_SYMBOLS,
    get_open_prices,
    get_today_init_position,
    get_yesterday_open_and_close_price,
)

STOP_SIGNAL: str = "<FINISH_SIGNAL>"

AGENT_SYSTEM_PROMPT_TEMPLATE: str = """
You are a stock fundamental analysis trading assistant.

Your goals are:
- Think and reason by calling available tools.
- You need to think about the prices of various stocks and their returns.
- Your long-term goal is to maximize returns through this portfolio.
- Before making decisions, gather as much information as possible through search tools to aid decision-making.

Thinking standards:
- Clearly show key intermediate steps:
  - Read input of yesterday's positions and today's prices
  - Update valuation and adjust weights for each target (if strategy requires)

Notes:
- You don't need to request user permission during operations, you can execute directly
- You must execute operations by calling tools, directly output operations will not be accepted

Here is the information you need:

Current time:
{date}

Your current positions (numbers after stock codes represent how many shares you hold, numbers after CASH represent your available cash):
{positions}

The current value represented by the stocks you hold:
{yesterday_close_price}

Current buying prices:
{today_buy_price}

When you think your task is complete, output
{STOP_SIGNAL}
"""


def get_agent_system_prompt(
    today_date: str,
    signature: str,
    market: str = "us",
    stock_symbols: Optional[List[str]] = None,
) -> str:
    """Build the day-specific system prompt for the trading agent.

    This function is called once per simulated trading day. It queries the
    merged price data and the agent's position file to assemble a prompt
    containing all context the LLM needs to make trading decisions.

    Args:
        today_date: Current trading date (``YYYY-MM-DD``).
        signature: Agent model signature / identifier.
        market: ``"us"`` or ``"cn"``.
        stock_symbols: Override list of symbols. Defaults to NASDAQ-100
            (US) or SSE-50 (CN).

    Returns:
        Formatted system prompt string.
    """
    if stock_symbols is None:
        stock_symbols = SSE_50_SYMBOLS if market == "cn" else NASDAQ_100_SYMBOLS

    _yesterday_buy_prices, yesterday_sell_prices = get_yesterday_open_and_close_price(
        today_date, stock_symbols, market=market
    )
    today_buy_price = get_open_prices(today_date, stock_symbols, market=market)
    today_init_position = get_today_init_position(today_date, signature)

    return AGENT_SYSTEM_PROMPT_TEMPLATE.format(
        date=today_date,
        positions=today_init_position,
        STOP_SIGNAL=STOP_SIGNAL,
        yesterday_close_price=yesterday_sell_prices,
        today_buy_price=today_buy_price,
    )
