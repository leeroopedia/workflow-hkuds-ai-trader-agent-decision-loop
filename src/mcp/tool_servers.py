"""
MCP Tool Server descriptions for the AI Trader agent.

The agent interacts with five MCP (Model Context Protocol) tool servers that
provide the capabilities needed during the decision loop. Each server runs as
an independent HTTP service and is accessed via the ``streamable_http``
transport.

This module documents the available tools. The actual MCP server
implementations live in the upstream AI-Trader repository
(https://github.com/HKUDS/AI-Trader) under ``agent_tools/``.

Tool Servers
------------

1. **Math** (default port 8000)
   - ``add(a, b)``, ``subtract(a, b)``, ``multiply(a, b)``, ``divide(a, b)``
   - Basic arithmetic for portfolio calculations.

2. **Trade** (default port 8002)
   - ``buy(symbol, amount, signature)`` - Buy *amount* shares of *symbol*.
   - ``sell(symbol, amount, signature)`` - Sell *amount* shares of *symbol*.
   - Writes transactions to ``position.jsonl`` and sets ``IF_TRADE=True``.

3. **Price Lookup** (default port 8003)
   - ``get_price(symbol, date)`` - Fetch price from local merged JSONL.
   - Applies date-masking to prevent future data leakage.

4. **News/Search** (default port 8004)
   - ``search_news(query)`` - Retrieve news and sentiment via Alpha Vantage.
   - Provides market context for fundamental analysis.

5. **Crypto Trade** (default port 8005, optional)
   - ``buy_crypto(symbol, amount, signature)``
   - ``sell_crypto(symbol, amount, signature)``
   - Fractional share trading for cryptocurrency markets.

Configuration
-------------
Port assignments are read from environment variables:

.. code-block:: bash

    MATH_HTTP_PORT=8000
    SEARCH_HTTP_PORT=8004
    TRADE_HTTP_PORT=8002
    GETPRICE_HTTP_PORT=8003
    CRYPTO_HTTP_PORT=8005
"""

from typing import Any, Dict


def get_default_mcp_config() -> Dict[str, Dict[str, Any]]:
    """Return a default MCP server configuration dict.

    This is the same config used by ``BaseAgent._get_default_mcp_config()``
    and is provided here for reference and standalone scripts.

    Returns:
        Dict mapping server name to transport config.
    """
    import os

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
