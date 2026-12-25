# Export base types and classes
from __future__ import annotations

import importlib
import importlib.util

from .base import (
    BaseTool,
    ToolCall,
    ToolCallStatus,
    ToolDescription,
    ToolMarkers,
    ToolType,
)
from .calculator_tool import CalculatorTool
from .python_tool import PythonTool, extract_python_code

__all__ = [
    "ToolCallStatus",
    "ToolType",
    "ToolCall",
    "ToolDescription",
    "ToolMarkers",
    "BaseTool",
    "PythonTool",
    "extract_python_code",
    "CalculatorTool",
]

if importlib.util.find_spec("daytona") is not None:
    try:
        DaytonaPythonTool = importlib.import_module(
            ".daytona_python_tool", __name__
        ).DaytonaPythonTool
    except ImportError:
        globals().pop("DaytonaPythonTool", None)
    else:
        __all__.append("DaytonaPythonTool")
else:
    globals().pop("DaytonaPythonTool", None)

if importlib.util.find_spec("blinkvm") is not None:
    try:
        BlinkVMPythonTool = importlib.import_module(
            ".blinkvm_python_tool", __name__
        ).BlinkVMPythonTool
    except ImportError:
        globals().pop("BlinkVMPythonTool", None)
    else:
        __all__.append("BlinkVMPythonTool")
else:
    globals().pop("BlinkVMPythonTool", None)
