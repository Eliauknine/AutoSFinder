"""
Target Project Parser (Section 4.3.2.1)

Extracts function names and definition bodies from C/C++ source code.
Performs exhaustive, rule-free parsing to avoid missing any potential
sensitive functions due to pre-filtering.
"""
import re
import logging
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FunctionInfo:
    """Represents a parsed function from source code.

    Attributes:
        name: Function name (without parameters).
        definition_body: Complete function definition (signature + body).
        file_path: Source file path where the function was found.
        line_number: Approximate starting line number (1-based).
    """
    name: str
    definition_body: str
    file_path: str
    line_number: int = 0


def parse_project(
    source_dir: str,
    language: str = "cpp",
    file_extensions: Optional[List[str]] = None,
    max_body_length: int = 8000,
) -> List[FunctionInfo]:
    """Parse a C/C++ project directory and extract all function definitions.

    Args:
        source_dir: Root directory of the target project source code.
        language: Source language ('cpp' for C/C++, others may be added).
        file_extensions: Override for file extensions to scan.
                         Default: ['.c', '.cpp', '.cc', '.cxx', '.h', '.hpp'].
        max_body_length: Maximum characters to capture for a function body.

    Returns:
        List of FunctionInfo for every function definition found.
    """
    if file_extensions is None:
        file_extensions = [".c", ".cpp", ".cc", ".cxx", ".h", ".hpp"]

    source_root = Path(source_dir)
    if not source_root.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    all_functions = []
    source_files = _collect_source_files(source_root, file_extensions)

    logger.info(
        f"Parsing {len(source_files)} source files in {source_dir}..."
    )

    for src_file in source_files:
        try:
            funcs = _parse_file(src_file, max_body_length)
            all_functions.extend(funcs)
        except Exception as e:
            logger.warning(f"Error parsing {src_file}: {e}")

    logger.info(
        f"Parse complete: {len(all_functions)} functions extracted "
        f"from {len(source_files)} files"
    )
    return all_functions


def _collect_source_files(
    root: Path, extensions: List[str]
) -> List[Path]:
    """Collect all source files with the given extensions."""
    files = []
    for ext in extensions:
        files.extend(root.rglob(f"*{ext}"))
    # Remove duplicates and sort
    return sorted(set(files))


def _parse_file(
    file_path: Path, max_body_length: int
) -> List[FunctionInfo]:
    """Parse a single source file and extract all function definitions.

    Uses regex-based pattern matching with brace counting to extract
    complete function bodies. Handles:
    - Free functions and methods
    - Namespace-scoped functions
    - Functions with template parameters
    - Functions with various return types
    """
    try:
        content = file_path.read_text(errors="ignore")
    except Exception:
        return []

    functions = []
    # Find function definition patterns: return_type func_name(... ) {
    # Pattern matches C/C++ function definitions including templates and qualifiers
    func_pattern = re.compile(
        r'(?:^|\n)\s*'                                 # Start of line
        r'(?:template\s*<[^>]*>\s*)?'                  # Optional template
        r'(?:virtual\s+)?'                             # Optional virtual
        r'(?:static\s+)?'                              # Optional static
        r'(?:inline\s+)?'                              # Optional inline
        r'(?:const\s+)?'                               # Optional const
        r'(?:[\w:]+(?:<[^>]*>)?[\s*&]+)+'             # Return type
        r'([\w:~]+)'                                   # Function name (group 1)
        r'\s*\([^)]*\)'                                # Parameter list
        r'\s*(?:const\s*)?'                            # Optional const qualifier
        r'\s*(?:override\s*)?'                         # Optional override
        r'\s*(?:final\s*)?'                            # Optional final
        r'\s*\{',                                      # Opening brace
        re.MULTILINE | re.VERBOSE,
    )

    for match in func_pattern.finditer(content):
        func_name = match.group(1)

        # Skip common non-function matches
        if _should_skip(func_name):
            continue

        start_pos = match.end() - 1  # position of '{'
        if start_pos >= len(content) or content[start_pos] != "{":
            continue

        # Brace matching to find function body end
        body_end = _find_closing_brace(content, start_pos)

        # Extract full definition (from match start to closing brace)
        full_def = content[match.start() : body_end]

        if len(full_def) > max_body_length:
            full_def = full_def[:max_body_length] + "\n// ... [truncated]"

        # Approximate line number
        line_number = content[: match.start()].count("\n") + 1

        functions.append(
            FunctionInfo(
                name=func_name,
                definition_body=full_def.strip(),
                file_path=str(file_path),
                line_number=line_number,
            )
        )

    return functions


def _should_skip(name: str) -> bool:
    """Determine if a name should be excluded from results.

    Filters out common keywords and standard patterns that are not actual
    C/C++ library functions.
    """
    skip_list = {
        "if", "else", "for", "while", "do", "switch", "case", "default",
        "return", "break", "continue", "goto", "NULL", "nullptr",
        "void", "int", "char", "long", "float", "double", "bool",
        "short", "unsigned", "signed", "size_t", "auto", "sizeof",
        "new", "delete", "class", "struct", "enum", "union", "typedef",
    }
    if name in skip_list:
        return True
    if name.startswith("_"):
        # Skip internal compiler/linker symbols
        if name.startswith("__"):
            return True
        if name.startswith("_Z"):  # mangled C++ names
            return True
    return False


def _find_closing_brace(content: str, open_pos: int) -> int:
    """Find the position of the matching closing brace.

    Args:
        content: Full file content.
        open_pos: Position of the opening brace '{'.

    Returns:
        Position AFTER the matching closing brace '}'.
    """
    brace_count = 0
    in_string = False
    in_char = False
    in_line_comment = False
    in_block_comment = False

    for i in range(open_pos, len(content)):
        c = content[i]
        prev = content[i - 1] if i > 0 else ""

        # Track string/comment state
        if not in_line_comment and not in_block_comment:
            if c == '"' and prev != "\\" and not in_char:
                in_string = not in_string
            elif c == "'" and prev != "\\" and not in_string:
                in_char = not in_char
            elif c == "/" and i + 1 < len(content) and not in_string and not in_char:
                if content[i + 1] == "/":
                    in_line_comment = True
                elif content[i + 1] == "*":
                    in_block_comment = True

        if in_line_comment and c == "\n":
            in_line_comment = False

        if in_block_comment and c == "*" and i + 1 < len(content) and content[i + 1] == "/":
            in_block_comment = False

        # Count braces outside strings/comments
        if not in_string and not in_char and not in_line_comment and not in_block_comment:
            if c == "{":
                brace_count += 1
            elif c == "}":
                brace_count -= 1
                if brace_count == 0:
                    return i + 1

    # Fall back to end of file
    return len(content)
