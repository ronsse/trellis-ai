"""Every messages-based LLM generation site uses the shared JSON parser.

The rule checks an actual parser call, not a bare import. It still cannot prove
that the parsed result belongs to the nearby generation response; #264's
per-site recipe tests remain the stronger behavioral check.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.ast_rules import (
    CallSite,
    assert_hand_read_floor,
    assert_scan_is_not_vacuous,
    calls_to_any,
    construction_names,
    generate_call_sites,
    iter_modules,
)

ROOT = Path(__file__).parents[3]
SRC = ROOT / "src"
HAND_READ_GENERATE_SITES = 6
NOT_JSON_SITES: dict[str, str] = {
    # The shadow pack judge asks for one bare word (helpful, unhelpful or
    # unsure) and accepts nothing else: a reply the strict label parser does not
    # recognise is recorded as ``unparsed``, never repaired. The shared JSON
    # parser's fence stripping and salvage would be the coercion that judge
    # exists to avoid.
    "trellis/learning/pack_judge.py": "single-word label, parsed strictly",
    # The local precedent distiller and merger ask for one JSON object of an
    # exact shape and record anything else as ``unparsed``: the shared parser's
    # fence stripping and salvage would be the repair that tier refuses.
    "trellis/learning/precedent_local.py": "exact-shape JSON, parsed strictly",
}
#: Single generate sites, by module and enclosing function, that need no
#: parser call of their own. A file's other generate sites are still checked.
NOT_JSON_SITE_FUNCTIONS: dict[tuple[str, str], str] = {
    # The tag eval's ``GuardedClient.generate`` is a pass-through client wrapper
    # (timeout, clock, exception class name): it returns the arm's reply
    # untouched to ``EnrichmentService``, whose own generate site parses it with
    # ``parse_json_response``. A parser call here would parse the reply twice.
    ("trellis_workers/model_eval/tags.py", "generate"): (
        "pass-through client wrapper; the caller parses the reply"
    ),
    # The extraction eval's client guard hands its reply untouched to
    # ``LLMExtractor.extract``, which parses it with its own salvaging parser.
    ("trellis_workers/model_eval/extraction.py", "generate"): (
        "pass-through client wrapper; the caller parses the reply"
    ),
}


def _enclosing_function(tree: ast.Module, node: ast.Call) -> str:
    """The innermost function around *node*, or ``<module>``."""
    found = "<module>"
    for candidate in ast.walk(tree):
        if isinstance(candidate, ast.FunctionDef | ast.AsyncFunctionDef) and any(
            inner is node for inner in ast.walk(candidate)
        ):
            # ast.walk is breadth-first, so a later match is nested deeper.
            found = candidate.name
    return found


def _violations(
    root: Path,
    site_exemptions: dict[tuple[str, str], str] | None = None,
) -> list[str]:
    exempt = NOT_JSON_SITE_FUNCTIONS if site_exemptions is None else site_exemptions
    violations: list[str] = []
    sites_by_path: dict[Path, list[CallSite]] = {}
    for site in generate_call_sites(root):
        sites_by_path.setdefault(site.path, []).append(site)
    for path, tree in iter_modules(root):
        relative = str(path.relative_to(root))
        sites = [
            site
            for site in sites_by_path.get(path, [])
            if (relative, _enclosing_function(tree, site.node)) not in exempt
        ]
        if not sites:
            continue
        if relative in NOT_JSON_SITES:
            continue
        parser_names = construction_names("parse_json_response", tree)
        parser_calls = calls_to_any(parser_names, tree)
        if not parser_calls:
            violations.append(f"{relative}: no parse_json_response call")
        violations.extend(
            f"{relative}:{site.lineno}: generate(**kwargs) cannot be classified"
            for site in sites
            if any(keyword.arg is None for keyword in site.node.keywords)
        )
    return violations


def _site_lines(root: Path) -> set[int]:
    return {site.lineno for site in generate_call_sites(root)}


def test_all_messages_generate_sites_use_shared_parser() -> None:
    sites = generate_call_sites(SRC)
    assert_hand_read_floor(
        len(sites),
        HAND_READ_GENERATE_SITES,
        subject="messages-based LLM generate",
    )
    assert _violations(SRC) == []


def test_advisory_generate_decoys_are_not_collected() -> None:
    sites = generate_call_sites(SRC)
    descriptions = [site.describe(SRC) for site in sites]
    assert all("days=days" not in description for description in descriptions)
    assert all(
        "advisory_generator.py" not in description for description in descriptions
    )


def test_generate_site_scan_is_not_vacuous(tmp_path: Path) -> None:
    assert_scan_is_not_vacuous(
        _site_lines,
        subject="generate",
        tmp_path=tmp_path,
        live_population=len(generate_call_sites(SRC)),
        floor=HAND_READ_GENERATE_SITES,
        args="messages=_messages",
        kwarg="messages",
        exempt={
            "partial_binding": (
                "A partial-bound method has no statically resolvable target name."
            ),
            "cross_module_subclass": (
                "Per-module name resolution cannot follow a binding defined elsewhere."
            ),
        },
    )


def test_rule_rejects_site_without_parser_and_opaque_kwargs(tmp_path: Path) -> None:
    package = tmp_path / "src"
    package.mkdir()
    (package / "missing.py").write_text(
        "async def run(client, messages):\n"
        "    return await client.generate(messages=messages)\n",
        encoding="utf-8",
    )
    (package / "opaque.py").write_text(
        "from trellis.llm.json_response import parse_json_response\n"
        "async def run(client, kwargs):\n"
        "    response = await client.generate(**kwargs)\n"
        "    return parse_json_response(response.content)\n",
        encoding="utf-8",
    )
    (package / "bound.py").write_text(
        "async def run(client, messages):\n"
        "    gen = client.generate\n"
        "    return await gen(messages=messages)\n",
        encoding="utf-8",
    )
    (package / "decoy.py").write_text(
        "def run(generator):\n    return generator.generate(days=3)\n",
        encoding="utf-8",
    )

    sites = generate_call_sites(package)
    descriptions = [site.describe(package) for site in sites]
    assert len(sites) == 3
    assert any("bound.py" in description for description in descriptions)
    assert all("decoy.py" not in description for description in descriptions)
    violations = _violations(package)
    assert any("missing.py: no parse_json_response call" in item for item in violations)
    assert any("bound.py: no parse_json_response call" in item for item in violations)
    assert any("cannot be classified" in item for item in violations)


def test_a_site_exemption_covers_its_own_function_only(tmp_path: Path) -> None:
    package = tmp_path / "src"
    package.mkdir()
    (package / "wrapper.py").write_text(
        "class Guard:\n"
        "    async def generate(self, *, messages):\n"
        "        return await self._inner.generate(messages=messages)\n",
        encoding="utf-8",
    )
    (package / "mixed.py").write_text(
        "class Guard:\n"
        "    async def generate(self, *, messages):\n"
        "        return await self._inner.generate(messages=messages)\n"
        "async def other(client, messages):\n"
        "    return await client.generate(messages=messages)\n",
        encoding="utf-8",
    )
    exemptions = {
        ("wrapper.py", "generate"): "pass-through",
        ("mixed.py", "generate"): "pass-through",
    }
    assert _violations(package, exemptions) == ["mixed.py: no parse_json_response call"]
    assert len(_violations(package, {})) == 2
