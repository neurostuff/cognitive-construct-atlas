"""Command line: the composition root, where adapters are chosen and handed to the use cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adapters.files import CognitiveAtlasDump, DirectoryTableSink, JsonCorpusRepository, JsonTaskInventory, read_json
from .application.audit import ApplyAudit, compile_round
from .application.export_release import ExportRelease
from .domain.contrast_context import OWN_SOURCES, WITHOUT_OWN
from .domain.normalization import resolution
from .domain.selection import RULES


def _export_release(a: argparse.Namespace) -> None:
    proposals = [read_json(p) for p in a.proposals]
    connect = read_json(a.connect) if a.connect else {}
    with open(a.identities) as f:
        identities = {r["analysis"]: r for r in map(json.loads, f)}
    use_case = ExportRelease(JsonCorpusRepository(a.corpus_dir), CognitiveAtlasDump(a.cogat), JsonTaskInventory(a.inventory),
                             DirectoryTableSink(a.out))
    release = use_case.run(
        a.corpus, identities, read_json(a.constructs),
        added_edges={(n, "c:" + x) for n, v in connect.items() for x in v["add"]},
        removed_edges=[e for p in proposals for e in p.get("edges", []) if e["decision"] == "remove"])
    print(json.dumps(release.summary, indent=1))


def _apply_audit(a: argparse.Namespace) -> None:
    res = resolution(read_json(a.normalize), read_json(a.overrides)["overrides"]) if a.normalize else None
    counts = ApplyAudit(JsonCorpusRepository(a.corpus_dir)).run(
        a.corpus_in, a.corpus_out, read_json(a.proposals), read_json(a.moves), res, a.concepts, a.edges,
        {"proposals": a.proposals, "moves": a.moves})
    print(a.corpus_out, json.dumps(counts))


def _compile_audit(a: argparse.Namespace) -> None:
    result = read_json(a.result)
    packets = [p for f in sorted(Path(a.packets).glob("batch_*.json")) for p in read_json(f)]
    proposals, moves = compile_round(result.get("result", result), packets, read_json(a.inventory) if a.inventory else None)
    Path(a.out).write_text(json.dumps(proposals, indent=1))
    if moves is not None:
        Path(a.moves_out).write_text(json.dumps(moves, indent=1))
    print(json.dumps(proposals["counts"], indent=1))


def _export_contrasts(a: argparse.Namespace) -> None:
    from .adapters.neurostore import CatalogFeatures, CatalogRevisions, JsonLines, PeakExportFile, RecordDirectory, TsvRows
    from .application.export_contrasts import ExportContrasts
    revisions = CatalogRevisions(a.catalog)
    features = RecordDirectory(a.records, a.catalog, revisions) if a.records else CatalogFeatures(a.catalog, revisions, a.source)
    inventory = JsonTaskInventory(a.inventory)
    with TsvRows(a.out) as sink, JsonLines(a.out + ".identities.jsonl") as identities:
        summary = ExportContrasts(PeakExportFile(a.peaks), features, sink, identities, inventory.stem).run(a.rule)
    summary["papers whose earlier revision verdicts are not in the catalog"] = revisions.incomplete
    Path(a.out + ".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _carry_over(a: argparse.Namespace) -> None:
    from .adapters.neurostore import AnalysisKeysFile, CatalogRevisions, PeakExportFile
    from .application.carry_over import CarryOver
    proposals = [read_json(p) for p in a.proposals]
    summary = CarryOver(JsonCorpusRepository(a.corpus_dir), PeakExportFile(a.peaks), CatalogRevisions(a.catalog),
                        AnalysisKeysFile(a.keys).keys, DirectoryTableSink(a.out)).run(
        a.corpus, set(read_json(a.phase)) if a.phase else set(), {x["analysis"] for p in proposals for x in p["wrong_construct"]})
    Path(a.out, "carry_over.summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _pool_constructs(a: argparse.Namespace) -> None:
    from .application.pool_constructs import PoolConstructs
    with open(a.identities) as f:
        identities = [json.loads(line) for line in f if line.strip()]
    from .adapters.claims import read_credits
    items, stance = a.claims.split(":")
    summary = PoolConstructs(JsonCorpusRepository(a.corpus_dir), DirectoryTableSink(a.out)).run(
        a.corpus, identities, read_json(a.carried), read_credits(items, stance, {}))
    Path(a.out, "pool_constructs.summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _apply_constructs(a: argparse.Namespace) -> None:
    from .application.apply_constructs import ApplyConstructs
    summary = ApplyConstructs(JsonCorpusRepository(a.corpus_dir)).run(a.corpus_in, a.corpus_out, read_json(a.constructs))
    print(json.dumps(summary, indent=1))


def _contrast_modality(a: argparse.Namespace) -> None:
    from .domain.modality import contrast_modality
    with open(a.identities) as f:
        out = {r["analysis"]: contrast_modality(r["modality"]) for r in map(json.loads, f)}
    Path(a.out).write_text(json.dumps(out))


def _bench_constructs(a: argparse.Namespace) -> None:
    from .adapters.legacy_hub import LegacyHubCatalog
    from .application.bench_constructs import BenchConstructs
    with open(a.identities) as f:
        identities = [json.loads(line) for line in f if line.strip()]
    hub_dir = Path(a.hub_dir)
    claims = None
    if a.claims:
        from .adapters.claims import catalog_papers, read_credits
        paper_of = catalog_papers(a.catalog)
        claims = {name: read_credits(items, stance, paper_of) for name, items, stance in
                  (c.split("=", 1)[:1] + c.split("=", 1)[1].split(":") for c in a.claims)}
    summary = BenchConstructs(JsonCorpusRepository(a.corpus_dir), LegacyHubCatalog(hub_dir / "hub.json", a.legacy_root),
                              JsonTaskInventory(a.inventory), DirectoryTableSink(a.out)).run(
        a.corpus, identities, read_json(a.carried), read_json(a.tiers), read_json(hub_dir / "corpus_assign.json"), claims,
        a.reps)
    table = summary.get("without the claims tier") or summary["all specific tiers"]
    print(json.dumps({k: v["release"] for k, v in table["held-out"].items() if not k.startswith("by ")}, indent=1))


def _terms(a: argparse.Namespace) -> dict:
    from .adapters.claims import construct_terms
    nodes = set(JsonCorpusRepository(a.corpus_dir).load(a.corpus).parents)
    return construct_terms(read_json(a.strings), read_json(a.taxonomy), read_json(a.normalize),
                           read_json(a.overrides)["overrides"], nodes)


def _claim_targets(a: argparse.Namespace) -> None:
    from .adapters.claims import PaperDirectories, RecordDirectoryConditions
    from .application.claim_search import IMAGING, ClaimTargets
    imaging = {p.stem[len(IMAGING):] for p in PaperDirectories([a.imaging]).refs()}
    terms = _terms(a)
    targets, dic, counts = ClaimTargets(RecordDirectoryConditions(a.records, a.catalog), JsonTaskInventory(a.inventory).stem,
                                        terms).run(imaging, a.workers)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in (("targets", targets), ("dictionary", dic), ("terms", {k: sorted(v) for k, v in terms.items()}),
                      ("claim_targets.summary", counts)):
        (out / f"{name}.json").write_text(json.dumps(obj))
    print(json.dumps(counts, indent=1))


def _claim_search(a: argparse.Namespace) -> None:
    from .adapters.claims import PaperDirectories
    from .adapters.neurostore import JsonLines
    from .application.claim_search import ClaimSearch
    d = Path(a.targets)
    inventory = JsonTaskInventory(a.inventory)
    with JsonLines(a.out) as sink:
        summary = ClaimSearch(PaperDirectories(a.papers), inventory, inventory.tasks(), sink).run(
            read_json(d / "targets.json"), read_json(d / "dictionary.json"), read_json(d / "terms.json"), a.workers)
    Path(a.out + ".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _read_lines(path: str) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _contrast_context(a: argparse.Namespace) -> None:
    from .adapters.contrast_context import (CatalogPaperText, CorpusTaskConstructs, RecordDirectoryAnalyses,
                                            TokenizerFile)
    from .adapters.neurostore import JsonLines
    from .application.contrast_context import ContrastContext
    inventory = JsonTaskInventory(a.inventory)
    tasks = CorpusTaskConstructs(JsonCorpusRepository(a.corpus_dir).load(a.task_corpus)) if a.task_corpus else None
    with JsonLines(a.out) as sink:
        summary = ContrastContext(RecordDirectoryAnalyses(a.records, a.catalog), CatalogPaperText(a.catalog),
                                  inventory, TokenizerFile(a.tokenizer), tasks, sink).run(
            read_json(a.pool), _read_lines(a.identities), inventory.tasks(), read_json(a.terms), a.workers, a.sources)
    Path(a.out + ".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["coverage"], indent=1))


def _label_sample(a: argparse.Namespace) -> None:
    from .adapters.claims import read_credits
    from .adapters.neurostore import JsonLines
    from .application.contrast_labels import LabelSample
    items, stance = a.claims.split(":")
    with JsonLines(a.out) as sink:
        summary = LabelSample(JsonCorpusRepository(a.corpus_dir), JsonTaskInventory(a.inventory),
                              CognitiveAtlasDump(a.cogat), sink).run(
            a.corpus, _read_lines(a.contexts), _read_lines(a.check_contexts), read_json(a.pool), read_json(a.terms),
            read_credits(items, stance, {}), a.seed)
    Path(a.out + ".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("items", "pairs", "candidates per item")}, indent=1))


def _label_contrasts(a: argparse.Namespace) -> None:
    from .adapters.contrast_labels import CodexReader, LabelDirectory
    from .application.contrast_labels import LabelContrasts
    counts = LabelContrasts(CodexReader(a.model, a.effort), LabelDirectory(a.out)).run(
        _read_lines(a.items), {"model": a.model, "effort": a.effort}, a.limit, a.pace)
    print(json.dumps(counts, indent=1))


def _label_map(a: argparse.Namespace) -> None:
    from .adapters.contrast_labels import CodexReader, LabelDirectory, read_lines
    from .application.contrast_labels import MapProposals
    counts = MapProposals(CodexReader(a.model, a.effort), JsonCorpusRepository(a.corpus_dir), CognitiveAtlasDump(a.cogat),
                          LabelDirectory(Path(a.labels, "map"))).run(
        a.corpus, read_lines(Path(a.labels, "labels.jsonl")), read_json(a.terms), {"model": a.model, "effort": a.effort},
        a.limit)
    print(json.dumps(counts, indent=1))


def _label_score(a: argparse.Namespace) -> None:
    from .adapters.contrast_labels import read_lines
    from .application.contrast_labels import ScoreLabels
    summary, proposals = ScoreLabels(JsonCorpusRepository(a.corpus_dir)).run(
        a.corpus, _read_lines(a.items), read_lines(Path(a.labels, "labels.jsonl")),
        read_lines(Path(a.labels, "map", "labels.jsonl")))
    Path(a.labels, "score.json").write_text(json.dumps(summary, indent=1))
    Path(a.labels, "proposals.json").write_text(json.dumps(proposals, indent=1))
    print(json.dumps(summary, indent=1))


def _check_features(a: argparse.Namespace) -> None:
    from .adapters.neurostore import record_features_for
    from .application.feature_parity import check_features
    with open(a.records) as f:
        result = check_features((json.loads(line) for line in f if line.strip()), record_features_for)
    print(json.dumps(result, indent=1))
    if not result["identical"]:
        raise SystemExit("the feature code does not reproduce Neurostore's stored features")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="construct-atlas", description=__doc__)
    sub = p.add_subparsers(required=True)
    e = sub.add_parser("export-release", help="write the release tables of a corpus")
    e.add_argument("--corpus-dir", default="."); e.add_argument("--corpus", required=True)
    e.add_argument("--identities", required=True, help="export-contrasts' OUT.identities.jsonl")
    e.add_argument("--constructs", required=True, help="pool-constructs' analysis_constructs.json")
    e.add_argument("--cogat", required=True, help="Cognitive Atlas concept dump")
    e.add_argument("--inventory", required=True, help="task inventory JSON")
    e.add_argument("--connect", help="add-only kind-of proposals (cogat_connect.json)")
    e.add_argument("--proposals", nargs="*", default=[], help="audit proposals files (their edge removals)")
    e.add_argument("--out", required=True); e.set_defaults(func=_export_release)
    x = sub.add_parser("apply-audit", help="apply an audit round's agreed changes to a corpus")
    x.add_argument("--corpus-dir", default="."); x.add_argument("--corpus-in", required=True); x.add_argument("--corpus-out", required=True)
    x.add_argument("--proposals", required=True); x.add_argument("--moves", required=True)
    x.add_argument("--normalize"); x.add_argument("--overrides")
    x.add_argument("--concepts", action="store_true"); x.add_argument("--edges", action="store_true"); x.set_defaults(func=_apply_audit)
    c = sub.add_parser("compile-audit", help="readers' verdicts -> proposals and task moves")
    c.add_argument("--result", required=True); c.add_argument("--packets", required=True); c.add_argument("--out", required=True)
    c.add_argument("--inventory"); c.add_argument("--moves-out"); c.set_defaults(func=_compile_audit)
    s = sub.add_parser("export-contrasts", help="the contrast export and each analysis's identity, features from records")
    s.add_argument("--peaks", required=True, help="every analysis with peaks (scripts/export_peaks.sh)")
    s.add_argument("--catalog", required=True, help="the ns-pond catalog.sqlite (read-only): revision maps, and the records")
    s.add_argument("--records", help="the migration's records directory (index.jsonl, blobs/) instead of the catalog's records")
    s.add_argument("--source", default="ns-27b", help="the record source in the catalog")
    s.add_argument("--inventory", required=True, help="task inventory JSON (task stems)")
    s.add_argument("--rule", default="unstated-is-healthy", choices=RULES, help="which analyses count as healthy")
    s.add_argument("--out", required=True, help="export TSV (and OUT.identities.jsonl, OUT.summary.json)"); s.set_defaults(func=_export_contrasts)
    o = sub.add_parser("carry-over", help="trace the release's analyses to the current ones and carry their constructs")
    o.add_argument("--corpus-dir", default="."); o.add_argument("--corpus", required=True, help="the release corpus (corpus_w_B.json)")
    o.add_argument("--peaks", required=True); o.add_argument("--keys", required=True, help="sql/analysis_keys.sql output")
    o.add_argument("--catalog", required=True); o.add_argument("--phase", help="phase readings JSON (keys: analysis ids)")
    o.add_argument("--proposals", nargs="*", default=[], help="audit proposals files"); o.add_argument("--out", required=True)
    o.set_defaults(func=_carry_over)
    q = sub.add_parser("pool-constructs", help="constructs per exported analysis: carried, pooled by identity (gated), task")
    q.add_argument("--corpus-dir", default="."); q.add_argument("--corpus", required=True, help="corpus with the task constructs")
    q.add_argument("--identities", required=True, help="export-contrasts' OUT.identities.jsonl")
    q.add_argument("--carried", required=True, help="carry-over's carried.json")
    q.add_argument("--claims", required=True, help="the literature claims: claim-search ITEMS.jsonl:STANCE.json (ft_stance.py apply)")
    q.add_argument("--out", required=True)
    q.set_defaults(func=_pool_constructs)
    m = sub.add_parser("contrast-modality", help="each exported analysis's modalities and material, for add_modality.py")
    m.add_argument("--identities", required=True, help="export-contrasts' OUT.identities.jsonl")
    m.add_argument("--out", required=True, help="contrast_modality.json"); m.set_defaults(func=_contrast_modality)
    y = sub.add_parser("apply-constructs", help="pool-constructs' constructs as the corpus's construct authors")
    y.add_argument("--corpus-dir", default="."); y.add_argument("--corpus-in", required=True); y.add_argument("--corpus-out", required=True)
    y.add_argument("--constructs", required=True, help="pool-constructs' analysis_constructs.json"); y.set_defaults(func=_apply_constructs)
    b = sub.add_parser("bench-constructs", help="score the construct sources on the carried analyses, leaving each paper out")
    b.add_argument("--corpus-dir", default="."); b.add_argument("--corpus", required=True, help="the release corpus (corpus_w_B.json)")
    b.add_argument("--identities", required=True, help="export-contrasts' OUT.identities.jsonl")
    b.add_argument("--carried", required=True, help="carry-over's carried.json")
    b.add_argument("--tiers", required=True, help="the release's constructs per analysis with their tier (contrast_constructs_phase.json)")
    b.add_argument("--hub-dir", required=True, help="the release's hub (hub.json, corpus_assign.json)")
    b.add_argument("--legacy-root", required=True, help="the repository's legacy/ directory")
    b.add_argument("--inventory", required=True, help="task inventory JSON (task families)")
    b.add_argument("--claims", nargs="*", default=[], help="claims sources as NAME=ITEMS.jsonl:STANCE.json")
    b.add_argument("--catalog", help="the ns-pond catalog.sqlite (read-only), to leave a claim's paper out")
    b.add_argument("--reps", type=int, default=1000, help="bootstrap resamples of papers")
    b.add_argument("--out", required=True); b.set_defaults(func=_bench_constructs)
    t = sub.add_parser("claim-targets", help="the claims search's targets and per-stem dictionary, from the records")
    t.add_argument("--records", required=True, help="the migration's records directory (index.jsonl, blobs/)")
    t.add_argument("--catalog", required=True, help="the ns-pond catalog.sqlite (read-only): articles to papers")
    t.add_argument("--imaging", required=True, help="the imaging papers' text directory (ns_<article>.json)")
    t.add_argument("--inventory", required=True, help="task inventory JSON (task stems)")
    t.add_argument("--corpus-dir", default="."); t.add_argument("--corpus", required=True, help="corpus whose concept nodes terms may name")
    t.add_argument("--strings", required=True, help="vocab/string_to_entries.json")
    t.add_argument("--taxonomy", required=True, help="the construct taxonomy (taxonomy.json)")
    t.add_argument("--normalize", required=True, help="cogat_normalize.json"); t.add_argument("--overrides", required=True, help="cogat_overrides.json")
    t.add_argument("--workers", type=int, default=16); t.add_argument("--out", required=True, help="directory")
    t.set_defaults(func=_claim_targets)
    w = sub.add_parser("claim-search", help="stance items: sentences naming a paper's own conditions and a construct")
    w.add_argument("--papers", nargs="+", required=True, help="paper text directories")
    w.add_argument("--targets", required=True, help="claim-targets' output directory")
    w.add_argument("--inventory", required=True, help="task inventory JSON (stems, names, patterns)")
    w.add_argument("--workers", type=int, default=16); w.add_argument("--out", required=True, help="items JSON lines")
    w.set_defaults(func=_claim_search)
    v = sub.add_parser("contrast-context", help="record and paper context of the analyses pooling leaves to the task")
    v.add_argument("--pool", required=True, help="pool-constructs' analysis_constructs.json")
    v.add_argument("--identities", required=True, help="export-contrasts' OUT.identities.jsonl")
    v.add_argument("--records", required=True, help="the migration's records directory (index.jsonl, blobs/)")
    v.add_argument("--catalog", required=True, help="the ns-pond catalog.sqlite (read-only): papers, their texts")
    v.add_argument("--inventory", required=True, help="task inventory JSON (stems, names, families, patterns)")
    v.add_argument("--terms", required=True, help="claim-targets' terms.json")
    v.add_argument("--tokenizer", required=True, help="the cross-encoder's tokenizer.json (DeBERTa-v3)")
    v.add_argument("--corpus-dir", default=".")
    v.add_argument("--task-corpus", help="corpus with the build's task constructs; without it the slot is left empty")
    v.add_argument("--sources", nargs="+", default=sorted(WITHOUT_OWN), choices=OWN_SOURCES,
                   help="the pooling sources whose own-rule analyses get a context (carried: a labeller's check set)")
    v.add_argument("--workers", type=int, default=16)
    v.add_argument("--out", required=True, help="identities JSON lines (and OUT.summary.json)")
    v.set_defaults(func=_contrast_context)
    m = sub.add_parser("label-sample", help="the identities to label for the contrast model, with their candidates")
    m.add_argument("--contexts", required=True, help="contrast-context's lines for the analyses needing constructs")
    m.add_argument("--check-contexts", required=True, help="contrast-context's lines with --sources carried")
    m.add_argument("--pool", required=True, help="pool-constructs' analysis_constructs.json (the carried constructs)")
    m.add_argument("--corpus-dir", default="."); m.add_argument("--corpus", required=True, help="corpus with the build's task constructs and hierarchy")
    m.add_argument("--inventory", required=True, help="task inventory JSON (families)")
    m.add_argument("--terms", required=True, help="claim-targets' terms.json")
    m.add_argument("--claims", required=True, help="the literature claims: claim-search ITEMS.jsonl:STANCE.json")
    m.add_argument("--cogat", required=True, help="Cognitive Atlas concept dump (definitions)")
    m.add_argument("--seed", default="contrast-labels-1")
    m.add_argument("--out", required=True, help="items JSON lines, in labelling order (and OUT.summary.json)")
    m.set_defaults(func=_label_sample)
    r = sub.add_parser("label-contrasts", help="label the sample's items through the codex CLI, resumably")
    r.add_argument("--items", required=True, help="label-sample's items"); r.add_argument("--out", required=True, help="labels directory")
    r.add_argument("--model", required=True); r.add_argument("--effort", required=True, choices=["minimal", "low", "medium", "high"])
    r.add_argument("--limit", type=int, default=0, help="calls this run (0: until every item is labelled)")
    r.add_argument("--pace", type=float, default=20.0, help="seconds between calls")
    r.set_defaults(func=_label_contrasts)
    j = sub.add_parser("label-map", help="map the labels' proposals onto existing nodes (LABELS_DIR/map), resumably")
    j.add_argument("--labels", required=True, help="labels directory")
    j.add_argument("--corpus-dir", default="."); j.add_argument("--corpus", required=True)
    j.add_argument("--terms", required=True, help="claim-targets' terms.json")
    j.add_argument("--cogat", required=True, help="Cognitive Atlas concept dump (definitions)")
    j.add_argument("--model", required=True); j.add_argument("--effort", required=True, choices=["minimal", "low", "medium", "high"])
    j.add_argument("--limit", type=int, default=0, help="calls this run (0: until every proposal is mapped)")
    j.set_defaults(func=_label_map)
    g = sub.add_parser("label-score", help="labels done and left, agreement with the check set, proposals mapped")
    g.add_argument("--items", required=True); g.add_argument("--labels", required=True, help="labels directory")
    g.add_argument("--corpus-dir", default="."); g.add_argument("--corpus", required=True); g.set_defaults(func=_label_score)
    k = sub.add_parser("check-features", help="Neurostore's feature code on its own stored records vs its stored features")
    k.add_argument("--records", required=True, help="sql/feature_parity.sql output (JSON lines)"); k.set_defaults(func=_check_features)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
