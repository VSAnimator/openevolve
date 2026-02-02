"""
Utilities for code parsing, diffing, and manipulation
"""

import re
from typing import Dict, List, Optional, Tuple, Union


def parse_evolve_blocks(code: str) -> List[Tuple[int, int, str]]:
    """
    Parse evolve blocks from code

    Args:
        code: Source code with evolve blocks

    Returns:
        List of tuples (start_line, end_line, block_content)
    """
    lines = code.split("\n")
    blocks = []

    in_block = False
    start_line = -1
    block_content = []

    for i, line in enumerate(lines):
        if "# EVOLVE-BLOCK-START" in line:
            in_block = True
            start_line = i
            block_content = []
        elif "# EVOLVE-BLOCK-END" in line and in_block:
            in_block = False
            blocks.append((start_line, i, "\n".join(block_content)))
        elif in_block:
            block_content.append(line)

    return blocks


def apply_diff(
    original_code: str,
    diff_text: str,
    diff_pattern: str = r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE",
) -> str:
    """
    Apply a diff to the original code

    Args:
        original_code: Original source code
        diff_text: Diff in the SEARCH/REPLACE format
        diff_pattern: Regex pattern for the SEARCH/REPLACE format

    Returns:
        Modified code
    """
    # Split into lines for easier processing
    original_lines = original_code.split("\n")
    result_lines = original_lines.copy()

    # Extract diff blocks
    diff_blocks = extract_diffs(diff_text, diff_pattern)

    # Apply each diff block
    for search_text, replace_text in diff_blocks:
        search_lines = search_text.split("\n")
        replace_lines = replace_text.split("\n")

        # Find where the search pattern starts in the original code
        for i in range(len(result_lines) - len(search_lines) + 1):
            if result_lines[i : i + len(search_lines)] == search_lines:
                # Replace the matched section
                result_lines[i : i + len(search_lines)] = replace_lines
                break

    return "\n".join(result_lines)


def extract_diffs(
    diff_text: str, diff_pattern: str = r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE"
) -> List[Tuple[str, str]]:
    """
    Extract diff blocks from the diff text

    Args:
        diff_text: Diff in the SEARCH/REPLACE format
        diff_pattern: Regex pattern for the SEARCH/REPLACE format

    Returns:
        List of tuples (search_text, replace_text)
    """
    diff_blocks = re.findall(diff_pattern, diff_text, re.DOTALL)
    return [(match[0].rstrip(), match[1].rstrip()) for match in diff_blocks]


def _strip_language_line_from_code(code: str, language: str) -> str:
    """
    Remove leading lines that are the language identifier or markdown code fences.
    LLMs sometimes output ```\\npython\\nimport ... so the first captured line is 'python',
    or nested fences so we capture "```python\\npython\\nimport...".
    """
    if not code:
        return code
    lines = code.split("\n")
    while lines:
        line = lines[0].strip()
        # Drop empty lines
        if not line:
            lines.pop(0)
            continue
        # Drop line that is exactly the language name (e.g. 'python')
        if language and line.lower() == language.lower():
            lines.pop(0)
            continue
        # Drop markdown code fence lines (``` or ```python etc.)
        if line.startswith("```"):
            lines.pop(0)
            continue
        break
    return "\n".join(lines).strip()


def _strip_trailing_list_markers(text: str) -> str:
    """
    Remove trailing hanging list markers (e.g. '\\n\\n2.' or ' 3.') from plan text.
    LLMs sometimes output numbered list intros like '1. ... 2.' with no content after '2.'.
    """
    if not text or not text.strip():
        return text
    # Strip trailing newlines + optional space + 1-2 digit number + period (list item with no content)
    return re.sub(r"\s*\n+\s*\d{1,2}\.\s*$", "", text).strip()


def parse_implementation_plan_and_code(
    llm_response: str, language: str = "python"
) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract Implementation Plan and Solution Code from an LLM response.
    Used when the prompt asks for "Implementation Plan:" then "Solution Code:" (e.g. for
    static seed example format). Backward compatible: if no plan section, returns (None, code).

    Args:
        llm_response: Response from the LLM
        language: Programming language for code block

    Returns:
        (implementation_plan or None, code or None)
    """
    plan: Optional[str] = None
    code: Optional[str] = None

    # Try to find "Implementation Plan:" ... "Solution Code:" ... code block
    plan_marker = re.compile(r"Implementation Plan\s*:\s*", re.IGNORECASE)
    solution_marker = re.compile(r"Solution Code\s*:\s*", re.IGNORECASE)

    plan_match = plan_marker.search(llm_response)
    solution_match = solution_marker.search(llm_response)

    if plan_match and solution_match and plan_match.end() < solution_match.start():
        plan = llm_response[plan_match.end() : solution_match.start()].strip()
        plan = _strip_trailing_list_markers(plan)
    if solution_match:
        after_solution = llm_response[solution_match.end() :].strip()
        # Code block after Solution Code: require newline after ``` so we don't capture "python" as code
        code_block_pattern = r"```(?:" + re.escape(language) + r")?\s*\n(.*?)```"
        code_matches = re.findall(code_block_pattern, after_solution, re.DOTALL)
        if code_matches:
            code = code_matches[0].strip()
        if not code:
            code_block_pattern = r"```\s*\n?(.*?)```"
            code_matches = re.findall(code_block_pattern, after_solution, re.DOTALL)
            if code_matches:
                code = code_matches[0].strip()
        if code:
            code = _strip_language_line_from_code(code, language)

    if code is None:
        code = parse_full_rewrite(llm_response, language)
    if code:
        code = _strip_language_line_from_code(code, language)
    return (plan if plan else None, code)


def parse_full_rewrite(llm_response: str, language: str = "python") -> Optional[str]:
    """
    Extract a full rewrite from an LLM response

    Args:
        llm_response: Response from the LLM
        language: Programming language

    Returns:
        Extracted code or None if not found
    """
    code_block_pattern = r"```" + re.escape(language) + r"\s*\n(.*?)```"
    matches = re.findall(code_block_pattern, llm_response, re.DOTALL)

    if matches:
        code = matches[0].strip()
        return _strip_language_line_from_code(code, language)

    # Fallback to any code block (capture after optional ```lang - may include "python" as first line)
    code_block_pattern = r"```\s*\n?(.*?)```"
    matches = re.findall(code_block_pattern, llm_response, re.DOTALL)

    if matches:
        code = matches[0].strip()
        return _strip_language_line_from_code(code, language)

    # Fallback to plain text
    return llm_response


def format_diff_summary(diff_blocks: List[Tuple[str, str]]) -> str:
    """
    Create a human-readable summary of the diff

    Args:
        diff_blocks: List of (search_text, replace_text) tuples

    Returns:
        Summary string
    """
    summary = []

    for i, (search_text, replace_text) in enumerate(diff_blocks):
        search_lines = search_text.strip().split("\n")
        replace_lines = replace_text.strip().split("\n")

        # Create a short summary
        if len(search_lines) == 1 and len(replace_lines) == 1:
            summary.append(f"Change {i+1}: '{search_lines[0]}' to '{replace_lines[0]}'")
        else:
            search_summary = (
                f"{len(search_lines)} lines" if len(search_lines) > 1 else search_lines[0]
            )
            replace_summary = (
                f"{len(replace_lines)} lines" if len(replace_lines) > 1 else replace_lines[0]
            )
            summary.append(f"Change {i+1}: Replace {search_summary} with {replace_summary}")

    return "\n".join(summary)


def calculate_edit_distance(code1: str, code2: str) -> int:
    """
    Calculate the Levenshtein edit distance between two code snippets

    Args:
        code1: First code snippet
        code2: Second code snippet

    Returns:
        Edit distance (number of operations needed to transform code1 into code2)
    """
    if code1 == code2:
        return 0

    # Simple implementation of Levenshtein distance
    m, n = len(code1), len(code2)
    dp = [[0 for _ in range(n + 1)] for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i

    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if code1[i - 1] == code2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,  # deletion
                dp[i][j - 1] + 1,  # insertion
                dp[i - 1][j - 1] + cost,  # substitution
            )

    return dp[m][n]


def extract_code_language(code: str) -> str:
    """
    Try to determine the language of a code snippet

    Args:
        code: Code snippet

    Returns:
        Detected language or "unknown"
    """
    # Look for common language signatures
    if re.search(r"^(import|from|def|class)\s", code, re.MULTILINE):
        return "python"
    elif re.search(r"^(package|import java|public class)", code, re.MULTILINE):
        return "java"
    elif re.search(r"^(#include|int main|void main)", code, re.MULTILINE):
        return "cpp"
    elif re.search(r"^(function|var|let|const|console\.log)", code, re.MULTILINE):
        return "javascript"
    elif re.search(r"^(module|fn|let mut|impl)", code, re.MULTILINE):
        return "rust"
    elif re.search(r"^(SELECT|CREATE TABLE|INSERT INTO)", code, re.MULTILINE):
        return "sql"

    return "unknown"
