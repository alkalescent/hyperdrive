"""Providers of market data, one module each, named after its class."""

# A provider extends MarketData, and DataSource imports the providers below that
# class. With DataSource loaded first, a module here can also be imported directly.
import hyperdrive.DataSource  # noqa: F401
