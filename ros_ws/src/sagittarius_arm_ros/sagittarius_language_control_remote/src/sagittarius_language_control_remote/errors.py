class LanguageControlError(Exception):
    """Base error for the language control stack."""


class UnsupportedStructureError(LanguageControlError):
    """Raised when a natural-language structure cannot be compiled safely."""


class ValidationError(LanguageControlError):
    """Raised when a structure spec violates workspace or stability rules."""


class BackendError(LanguageControlError):
    """Raised when a backend action fails."""


class PlanningError(LanguageControlError):
    """Raised when the planner cannot produce an executable plan."""


class McpProtocolError(LanguageControlError):
    """Raised when the MCP session receives invalid protocol messages."""

