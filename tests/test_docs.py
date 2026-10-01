import re
from pathlib import Path

DOCS = Path("docs")


def test_required_docs_exist():
    assert (DOCS / "product-brief.md").exists()
    assert (DOCS / "architecture.md").exists()


def test_architecture_has_mermaid_dataflow():
    text = (DOCS / "architecture.md").read_text()
    assert "```mermaid" in text
    assert "flowchart" in text


def test_architecture_covers_all_eight_sections():
    text = (DOCS / "architecture.md").read_text().lower()
    for section in ("component", "data flow", "state lifecycle", "scheduling",
                    "failure", "observability", "security"):
        assert section in text, f"architecture.md missing {section}"


def test_design_notes_exist():
    assert (DOCS / "design.md").exists()


def test_design_notes_state_what_was_not_measured():
    # The two gaps most flattering to omit must survive any future edit:
    # injection resistance was never measured, and claim support is the
    # verifier grading its own verdicts. Both are stated in the ecosystem
    # RESULTS.md; design notes that quietly drop them would overclaim
    # relative to the evidence the repo actually carries.
    text = (DOCS / "design.md").read_text().lower()
    assert "not measured" in text
    assert "self-reported" in text or "grading its own" in text


def test_opentelemetry_is_imported_only_by_obs():
    # The design keeps observability vendor SDKs out of src/ and OTel behind
    # one module. This makes that checkable instead of aspirational: every other
    # file reaches OTel only through signalbrief.obs's re-exported helpers.
    offenders = [
        str(path)
        for path in Path("src/signalbrief").rglob("*.py")
        if path.name != "obs.py" and "opentelemetry" in path.read_text()
    ]
    assert offenders == [], f"OTel imported outside obs.py: {offenders}"


def test_no_tracing_vendor_sdk_in_src():
    # Checks actual import statements, not prose: the docs and comments name
    # Phoenix/Langfuse/Jaeger as OTLP-compatible backends on purpose --
    # that's the point of vendor neutrality, not a violation of it.
    banned = ("langsmith", "langfuse", "openinference", "arize")
    offenders = [
        f"{path}: {line.strip()}"
        for path in Path("src/signalbrief").rglob("*.py")
        for line in path.read_text().splitlines()
        if (line.strip().startswith("import ")
            or line.strip().startswith("from "))
        and any(name in line.lower() for name in banned)
    ]
    assert offenders == [], f"vendor SDK import in src/: {offenders}"


_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def _markdown_files():
    files = [Path("README.md")]
    files += [p for p in DOCS.rglob("*.md") if "superpowers" not in p.parts]
    files += list(Path("evals").rglob("*.md"))
    return files


def test_relative_links_in_markdown_resolve():
    # Files moved during cleanup; a link that 404s on GitHub is the first
    # thing a new reader hits.
    broken = []
    for md in _markdown_files():
        for target in _LINK.findall(md.read_text()):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            if not (md.parent / target.split("#", 1)[0]).exists():
                broken.append(f"{md}: {target}")
    assert broken == [], broken


def test_architecture_flow_names_every_run_once_stage():
    # architecture.md is the first doc a reader opens after the README. It
    # drifted from run.py once -- no dedup stage in the flow, five LLM stages
    # where there are three -- so the stage names are read from the code.
    spans = re.findall(r'stage_span\(\s*"([a-z_]+)"',
                       Path("src/signalbrief/run.py").read_text())
    assert spans == ["plan", "retrieve", "dedup", "extract", "event_extract",
                     "recency", "cluster", "verify", "novelty"]
    text = (DOCS / "architecture.md").read_text()
    flow = text.split("```mermaid", 1)[1].split("```", 1)[0].lower()
    flow = flow.replace("_", " ").replace("-", " ")
    missing = [s for s in spans if s.replace("_", " ") not in flow]
    assert missing == [], f"stages missing from the mermaid flow: {missing}"
    assert "five stages" not in text
