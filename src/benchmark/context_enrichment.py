"""Context enrichment for benchmark tasks.

When context_enhanced mode is enabled, this module analyzes benchmark
task metadata and generates focused context that helps the model
understand file relationships, call chains, and dependencies.

This simulates what the Context Staging Agent does in production:
pre-positioned markdown files that tell the benchmark what it needs to know.
"""

from __future__ import annotations

import re


def enrich_task_prompt(task) -> str:
    """Enrich a task's prompt with structural context.

    Analyzes the task's context_text to extract:
    - File names and their roles
    - Function call relationships (who calls what)
    - Import chains

    Returns an enriched prompt with this structural info prepended.
    """
    if not task.context_text:
        return task.prompt

    # Extract file boundaries from context
    files = _extract_files(task.context_text)
    if not files:
        return task.prompt

    # Build relationship map
    relationships = _extract_relationships(files)

    # Build enrichment header
    lines = ["## File Structure and Relationships"]
    for fname, content in files.items():
        lines.append(f"\n### {fname}")
        # Find what functions are defined
        funcs = _extract_functions(content)
        if funcs:
            lines.append(f"Defines: {', '.join(funcs)}")

    if relationships:
        lines.append("\n### Call Relationships")
        for caller, callees in relationships.items():
            for callee in callees:
                lines.append(f"- {caller} calls {callee}")

    lines.append("\n### IMPORTANT: When renaming a function, you MUST update ALL callers listed above.")
    lines.append("List every file that needs to change and show the exact changes.\n")

    enrichment = "\n".join(lines)

    # Return enriched prompt
    if task.context_text:
        return f"{enrichment}\n\nCode:\n{task.context_text}\n\n{task.prompt}"
    return f"{enrichment}\n\n{task.prompt}"


def _extract_files(context: str) -> dict[str, str]:
    """Extract file contents from context text.

    Looks for patterns like:
    # file: path/to/file.py
    or
    --- path/to/file.py ---
    or
    # filename.py (comment at start of code block)
    """
    files: dict[str, str] = {}

    # Try "# file:" pattern
    parts = re.split(r'#\s*file:\s*(\S+)', context)
    if len(parts) > 1:
        for i in range(1, len(parts), 2):
            if i + 1 < len(parts):
                files[parts[i]] = parts[i + 1].strip()
        return files

    # Try "--- filename ---" pattern
    parts = re.split(r'---\s*(\S+\.py)\s*---', context)
    if len(parts) > 1:
        for i in range(1, len(parts), 2):
            if i + 1 < len(parts):
                files[parts[i]] = parts[i + 1].strip()
        return files

    # Try "# filename.py" comment header pattern (used by multifile tasks)
    # Split on "---" separators first, then look for "# filename.py" headers
    blocks = re.split(r'\n---\n', context)
    for block in blocks:
        block = block.strip()
        header_match = re.match(r'^#\s*(\S+\.py)\s*\n', block)
        if header_match:
            fname = header_match.group(1)
            files[fname] = block

    return files


def _extract_functions(content: str) -> list[str]:
    """Extract function/method names from Python code."""
    return re.findall(r'def\s+(\w+)\s*\(', content)


def _extract_relationships(files: dict[str, str]) -> dict[str, list[str]]:
    """Extract call relationships between files.

    For each file, find which functions from OTHER files it calls.
    """
    # Build function-to-file map
    func_to_file: dict[str, str] = {}
    for fname, content in files.items():
        for func in _extract_functions(content):
            func_to_file[func] = fname

    # Find cross-file calls
    relationships: dict[str, list[str]] = {}
    for fname, content in files.items():
        for func, source_file in func_to_file.items():
            if source_file != fname:
                # Check if this file calls this function
                pattern = rf'\b{re.escape(func)}\s*\('
                if re.search(pattern, content):
                    if fname not in relationships:
                        relationships[fname] = []
                    relationships[fname].append(f"{func}() (from {source_file})")

    return relationships
