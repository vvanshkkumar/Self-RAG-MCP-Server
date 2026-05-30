"""Project-specific exceptions."""


class ConfigurationError(RuntimeError):
    """Raised when a required environment value is missing."""

