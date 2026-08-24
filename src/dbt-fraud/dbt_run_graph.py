"""Turn one dbt invocation's artifacts into an interactive execution graph.

Reads from a per-invocation dbt target directory:
  manifest.json      the full project DAG and per-node metadata
  run_results.json   status, timing and messages for the nodes that executed
  sources.json       source freshness results, when a freshness run happened

The two main artifacts join on unique_id: manifest.json contributes the graph
structure (parent_map) and node metadata, run_results.json contributes what
actually happened. The merge is written as run_graph.json, a stable
intermediate format, and rendered as execution_graph.html, a single
self-contained cytoscape.js page (vendored libraries inlined, dagre layout,
side panel with compiled SQL, timing, test results and errors). Steps that run
outside dbt, such as the Trino to feature-group ingestion, are added by the
caller as external nodes so the page shows the whole pipeline run.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

RUN_GRAPH_VERSION = 1
RUN_GRAPH_FILENAME = "run_graph.json"
EXECUTION_GRAPH_FILENAME = "execution_graph.html"

VENDOR_DIR = Path(__file__).resolve().parent / "vendor"
# Load order matters: cytoscape-dagre registers itself against the cytoscape
# and dagre globals defined by the first two.
VENDOR_JS = ["cytoscape.min.js", "dagre.min.js", "cytoscape-dagre.min.js"]

RESOURCE_KINDS = {
    "model": "model",
    "seed": "seed",
    "snapshot": "snapshot",
    "source": "source",
    "test": "test",
    "unit_test": "test",
    "exposure": "exposure",
}


def _load_json(path: Path, required: bool = True):
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"dbt artifact not found: {path}")
        return None
    return json.loads(path.read_text())


def _normalize_status(status: str | None) -> str:
    if not status:
        return "not_run"
    status = str(status).lower()
    if "error" in status:  # covers "error" and "runtime error"
        return "error"
    if status == "partial success":
        return "warn"
    if status in ("success", "pass", "warn", "fail", "skipped"):
        return status
    return status


def _ancestors(ids, parent_map):
    seen = set()
    frontier = list(ids)
    while frontier:
        node = frontier.pop()
        for parent in parent_map.get(node, []):
            if parent not in seen:
                seen.add(parent)
                frontier.append(parent)
    return seen


def _timing_steps(result) -> list[dict]:
    steps = []
    for step in result.get("timing", []):
        steps.append(
            {
                "name": step.get("name"),
                "started_at": step.get("started_at"),
                "completed_at": step.get("completed_at"),
            }
        )
    return steps


def _compiled_sql(definition, result) -> str | None:
    for candidate in (
        (result or {}).get("compiled_code"),
        definition.get("compiled_code"),
    ):
        if candidate and candidate.strip():
            return candidate.strip()
    compiled_path = definition.get("compiled_path")
    if compiled_path and Path(compiled_path).is_file():
        return Path(compiled_path).read_text().strip()
    return None


def _dbt_node(uid, definition, result, freshness) -> dict:
    kind = RESOURCE_KINDS[definition["resource_type"]]
    if kind == "source":
        label = f"{definition['source_name']}.{definition['name']}"
    else:
        label = definition["name"]

    status = _normalize_status(result.get("status")) if result else "not_run"
    if not result and freshness:
        status = _normalize_status(freshness.get("status"))

    detail = {
        "resource_type": definition["resource_type"],
        "materialized": definition.get("config", {}).get("materialized"),
        "relation": definition.get("relation_name"),
        "schema": definition.get("schema"),
        "description": definition.get("description") or None,
        "path": definition.get("original_file_path"),
        "tags": definition.get("tags") or None,
        "column": definition.get("column_name"),
        "test_type": (definition.get("test_metadata") or {}).get("name"),
        "compiled_sql": _compiled_sql(definition, result),
    }
    if result:
        detail.update(
            {
                "message": result.get("message"),
                "failures": result.get("failures"),
                "rows_affected": (result.get("adapter_response") or {}).get(
                    "rows_affected"
                ),
                "timing": _timing_steps(result),
            }
        )
    if freshness:
        detail["freshness"] = {
            "status": freshness.get("status"),
            "max_loaded_at": freshness.get("max_loaded_at"),
            "snapshotted_at": freshness.get("snapshotted_at"),
        }
    return {
        "id": uid,
        "label": label,
        "kind": kind,
        "status": status,
        "executed": result is not None,
        "execution_time": result.get("execution_time") if result else None,
        "detail": {k: v for k, v in detail.items() if v is not None},
    }


def _external_node(spec: dict) -> dict:
    node = {
        "id": spec["id"],
        "label": spec["label"],
        "kind": "external",
        "status": _normalize_status(spec.get("status")),
        "executed": True,
        "execution_time": spec.get("execution_time"),
        "detail": spec.get("detail", {}),
    }
    node["detail"].setdefault("resource_type", "external step")
    return node


def build_run_graph(target_dir: Path, external_nodes=()) -> dict:
    """Join the artifacts in target_dir into the run_graph.json structure.

    external_nodes: steps that ran outside dbt, each a dict with id, label,
    status, execution_time, depends_on (list of dbt unique_ids) and an
    optional detail dict for the side panel.
    """
    target_dir = Path(target_dir)
    manifest = _load_json(target_dir / "manifest.json")
    run_results = _load_json(target_dir / "run_results.json", required=False) or {}
    sources = _load_json(target_dir / "sources.json", required=False) or {}

    definitions = {
        **manifest.get("nodes", {}),
        **manifest.get("sources", {}),
        **manifest.get("exposures", {}),
    }
    definitions = {
        uid: d for uid, d in definitions.items() if d["resource_type"] in RESOURCE_KINDS
    }
    results = {r["unique_id"]: r for r in run_results.get("results", [])}
    freshness = {r["unique_id"]: r for r in sources.get("results", [])}
    parent_map = manifest.get("parent_map", {})

    # Show what ran plus the lineage it came from, not the whole project.
    include = set(results) | set(freshness)
    include |= _ancestors(include, parent_map)
    include &= set(definitions)
    if not include:  # nothing executed: fall back to the full project DAG
        include = set(definitions)

    nodes = [
        _dbt_node(uid, definitions[uid], results.get(uid), freshness.get(uid))
        for uid in sorted(include)
    ]
    edges = [
        {
            "source": parent,
            "target": uid,
            "kind": "test" if RESOURCE_KINDS[definitions[uid]["resource_type"]] == "test" else "flow",
        }
        for uid in sorted(include)
        for parent in sorted(parent_map.get(uid, []))
        if parent in include
    ]

    for spec in external_nodes:
        nodes.append(_external_node(spec))
        edges.extend(
            {"source": parent, "target": spec["id"], "kind": "external"}
            for parent in spec.get("depends_on", [])
            if parent in include
        )

    counts: dict[str, int] = {}
    for node in nodes:
        counts[node["status"]] = counts.get(node["status"], 0) + 1

    manifest_meta = manifest.get("metadata", {})
    results_meta = run_results.get("metadata", {})
    return {
        "version": RUN_GRAPH_VERSION,
        "meta": {
            "project": manifest_meta.get("project_name"),
            "adapter": manifest_meta.get("adapter_type"),
            "dbt_version": results_meta.get("dbt_version")
            or manifest_meta.get("dbt_version"),
            "invocation_id": results_meta.get("invocation_id"),
            "generated_at": results_meta.get("generated_at")
            or manifest_meta.get("generated_at"),
            "elapsed_time": run_results.get("elapsed_time"),
            "counts": counts,
        },
        "nodes": nodes,
        "edges": edges,
    }


def render_execution_graph_html(graph: dict, title: str | None = None) -> str:
    vendor_js = "\n".join(
        (VENDOR_DIR / name).read_text()
        if (VENDOR_DIR / name).is_file()
        # Hopsworks job file staging co-locates dependencies flat, next to
        # this module, without the vendor/ directory.
        else (Path(__file__).resolve().parent / name).read_text()
        for name in VENDOR_JS
    )
    meta = graph["meta"]
    title = title or f"{meta.get('project') or 'dbt'} run"
    subtitle_bits = [
        f"dbt {meta['dbt_version']}" if meta.get("dbt_version") else None,
        meta.get("adapter"),
        f"{meta['elapsed_time']:.1f}s" if meta.get("elapsed_time") is not None else None,
        meta.get("generated_at"),
    ]
    subtitle = " · ".join(bit for bit in subtitle_bits if bit)
    return (
        _PAGE_TEMPLATE.replace("__TITLE__", html.escape(title))
        .replace("__SUBTITLE__", html.escape(subtitle))
        .replace("__VENDOR_JS__", vendor_js)
        .replace(
            "__GRAPH_JSON__",
            json.dumps(graph, ensure_ascii=False, separators=(",", ":")).replace(
                "</", "<\\/"
            ),
        )
    )


def write_execution_graph(target_dir: Path, external_nodes=(), title=None) -> Path:
    """Write run_graph.json and execution_graph.html into target_dir."""
    target_dir = Path(target_dir)
    graph = build_run_graph(target_dir, external_nodes)
    (target_dir / RUN_GRAPH_FILENAME).write_text(json.dumps(graph, indent=2))
    out = target_dir / EXECUTION_GRAPH_FILENAME
    out.write_text(render_execution_graph_html(graph, title))
    return out


_PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7;
  --surface-1: #fcfcfb;
  --ink: #0b0b0b;
  --ink-2: #52514e;
  --ink-muted: #898781;
  --grid: #e1e0d9;
  --baseline: #c3c2b7;
  --border: rgba(11, 11, 11, 0.10);
  --accent: #2a78d6;
  --status-good: #0ca30c;
  --status-warning: #fab219;
  --status-serious: #ec835a;
  --status-critical: #d03b3b;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --page: #0d0d0d;
    --surface-1: #1a1a19;
    --ink: #ffffff;
    --ink-2: #c3c2b7;
    --ink-muted: #898781;
    --grid: #2c2c2a;
    --baseline: #383835;
    --border: rgba(255, 255, 255, 0.10);
    --accent: #3987e5;
  }
}
* { box-sizing: border-box; }
html, body { height: 100%; }
body {
  margin: 0;
  background: var(--page);
  color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 13px;
  display: flex;
  flex-direction: column;
}
header {
  padding: 10px 16px 8px;
  border-bottom: 1px solid var(--grid);
  background: var(--surface-1);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 18px;
}
header h1 { font-size: 15px; font-weight: 600; margin: 0; }
header .subtitle { color: var(--ink-2); font-size: 12px; }
.chips { display: flex; gap: 6px; flex-wrap: wrap; }
.chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 2px 9px;
  font-size: 12px;
  color: var(--ink-2);
  background: var(--page);
}
.chip .dot { width: 8px; height: 8px; border-radius: 50%; }
.controls { margin-left: auto; display: flex; gap: 6px; align-items: center; }
.controls button {
  font: inherit;
  font-size: 12px;
  color: var(--ink-2);
  background: var(--surface-1);
  border: 1px solid var(--baseline);
  border-radius: 6px;
  padding: 3px 10px;
  cursor: pointer;
}
.controls button.active { color: var(--ink); border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
.controls button:hover { border-color: var(--ink-muted); }
main { flex: 1; display: flex; min-height: 0; }
#cy { flex: 1; min-width: 0; position: relative; }
#empty-note {
  position: absolute;
  top: 14px;
  left: 50%;
  transform: translateX(-50%);
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 6px 14px;
  color: var(--ink-2);
  display: none;
  z-index: 5;
}
#panel {
  width: 380px;
  flex: none;
  border-left: 1px solid var(--grid);
  background: var(--surface-1);
  overflow-y: auto;
  padding: 14px 16px;
}
#panel .placeholder { color: var(--ink-muted); margin-top: 8px; }
#panel h2 { font-size: 14px; margin: 0 0 8px; word-break: break-word; }
.badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  font-weight: 600;
  border-radius: 999px;
  border: 1px solid var(--border);
  padding: 2px 10px;
  margin-bottom: 12px;
}
.badge .dot { width: 9px; height: 9px; border-radius: 50%; }
dl { display: grid; grid-template-columns: 120px 1fr; gap: 4px 10px; margin: 0 0 12px; }
dt { color: var(--ink-muted); }
dd { margin: 0; color: var(--ink); word-break: break-word; }
#panel h3 {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--ink-muted);
  margin: 14px 0 6px;
}
pre {
  background: var(--page);
  border: 1px solid var(--grid);
  border-radius: 6px;
  padding: 8px 10px;
  overflow-x: auto;
  font-size: 11.5px;
  line-height: 1.45;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 0 0 10px;
}
pre.problem { border-color: var(--status-critical); }
.legend { display: flex; gap: 12px; align-items: center; color: var(--ink-muted); font-size: 11.5px; flex-wrap: wrap; }
.legend svg { vertical-align: -2px; margin-right: 3px; }
#tooltip {
  position: fixed;
  pointer-events: none;
  background: var(--surface-1);
  color: var(--ink);
  border: 1px solid var(--border);
  border-radius: 6px;
  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.18);
  padding: 6px 9px;
  font-size: 12px;
  max-width: 320px;
  display: none;
  z-index: 10;
}
#tooltip .sub { color: var(--ink-2); font-size: 11px; }
</style>
<script>__VENDOR_JS__</script>
</head>
<body>
<header>
  <div>
    <h1>__TITLE__</h1>
    <div class="subtitle">__SUBTITLE__</div>
  </div>
  <div class="chips" id="chips"></div>
  <div class="controls">
    <button data-filter="all" class="active">All</button>
    <button data-filter="issues">Issues</button>
    <button data-filter="tests">Tests</button>
    <button id="fit">Fit</button>
  </div>
  <div class="legend" id="legend"></div>
</header>
<main>
  <div id="cy"><div id="empty-note"></div></div>
  <aside id="panel"><div class="placeholder">Select a node to see its status, timing, compiled SQL and messages.</div></aside>
</main>
<div id="tooltip"></div>
<script type="application/json" id="run-graph-data">__GRAPH_JSON__</script>
<script>
(function () {
  'use strict';
  var data = JSON.parse(document.getElementById('run-graph-data').textContent);

  var STATUS_LABEL = { success: 'success', pass: 'pass', warn: 'warn', fail: 'fail', error: 'error', skipped: 'skipped', not_run: 'not run' };
  var STATUS_VAR = {
    success: '--status-good', pass: '--status-good', warn: '--status-warning',
    fail: '--status-serious', error: '--status-critical', skipped: '--ink-muted'
  };
  var STATUS_ICON = { success: '\\u2713', pass: '\\u2713', warn: '!', fail: '\\u2715', error: '\\u2715', skipped: '\\u2013', not_run: '\\u00b7' };
  var KIND_SHAPE = { source: 'ellipse', model: 'round-rectangle', seed: 'barrel', snapshot: 'rhomboid', test: 'diamond', external: 'cut-rectangle', exposure: 'tag' };
  var ISSUE = { warn: true, fail: true, error: true, skipped: true };

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }
  function statusColor(status) {
    return cssVar(STATUS_VAR[status] || '--baseline');
  }
  function seconds(value) {
    return value == null ? null : value.toFixed(value < 10 ? 2 : 1) + 's';
  }

  // Cytoscape's width:'label' is deprecated, so size container nodes from a
  // measured label width instead.
  var measure = document.createElement('canvas').getContext('2d');
  measure.font = '11px system-ui, sans-serif';
  var elements = [];
  data.nodes.forEach(function (n) {
    elements.push({ data: {
      id: n.id, label: n.label, kind: n.kind, status: n.status, node: n,
      w: Math.ceil(measure.measureText(n.label).width) + 6
    } });
  });
  data.edges.forEach(function (e) {
    elements.push({ data: { id: e.source + '=>' + e.target, source: e.source, target: e.target, kind: e.kind } });
  });

  function layoutOptions() {
    return { name: 'dagre', rankDir: 'LR', nodeSep: 24, rankSep: 90, edgeSep: 12, padding: 24, fit: true };
  }

  function buildStyle() {
    // Container-shaped nodes carry their label inside the shape (labels under
    // nodes collide with edges in a left-to-right DAG); tests are small
    // diamonds with the label beside them.
    var style = [
      { selector: 'node', style: {
        'background-color': cssVar('--surface-1'),
        'border-width': 1.5,
        'border-color': cssVar('--baseline'),
        label: 'data(label)',
        color: cssVar('--ink'),
        'font-family': 'system-ui, sans-serif',
        'font-size': 11,
        'text-valign': 'center',
        'text-halign': 'center',
        'text-wrap': 'none',
        width: 'data(w)',
        height: 16,
        padding: '9px'
      } }
    ];
    Object.keys(KIND_SHAPE).forEach(function (kind) {
      style.push({ selector: 'node[kind="' + kind + '"]', style: { shape: KIND_SHAPE[kind] } });
    });
    Object.keys(STATUS_VAR).forEach(function (status) {
      style.push({ selector: 'node[status="' + status + '"]', style: {
        'border-color': statusColor(status),
        'background-color': statusColor(status),
        'background-opacity': 0.14
      } });
    });
    style.push(
      { selector: 'node[kind="external"]', style: { padding: '12px' } },
      { selector: 'node[kind="test"]', style: {
        width: 16, height: 16, padding: '0px',
        'background-opacity': 1,
        'text-halign': 'right',
        'text-margin-x': 8,
        'font-size': 10.5,
        color: cssVar('--ink-2')
      } },
      { selector: 'node[status="not_run"]', style: {
        'border-color': cssVar('--baseline'),
        'background-color': cssVar('--surface-1'),
        'background-opacity': 1,
        color: cssVar('--ink-2')
      } },
      { selector: 'node:selected', style: { 'border-width': 3, 'border-color': cssVar('--accent') } },
      { selector: 'edge', style: {
        width: 1.5,
        'curve-style': 'bezier',
        'line-color': cssVar('--baseline'),
        'target-arrow-color': cssVar('--baseline'),
        'target-arrow-shape': 'triangle',
        'arrow-scale': 0.8
      } },
      { selector: 'edge[kind="test"]', style: { 'line-style': 'dashed' } },
      { selector: '.hidden', style: { display: 'none' } }
    );
    return style;
  }

  var cy = cytoscape({
    container: document.getElementById('cy'),
    elements: elements,
    style: buildStyle(),
    layout: layoutOptions(),
    boxSelectionEnabled: false
  });
  window.cyGraph = cy;

  if (window.matchMedia) {
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', function () {
      cy.style(buildStyle());
    });
  }

  /* ---- header chips and legend ---- */
  var chips = document.getElementById('chips');
  ['success', 'pass', 'warn', 'fail', 'error', 'skipped', 'not_run'].forEach(function (status) {
    var count = data.meta.counts[status];
    if (!count) return;
    var chip = document.createElement('span');
    chip.className = 'chip';
    var dot = document.createElement('span');
    dot.className = 'dot';
    dot.style.background = statusColor(status);
    chip.appendChild(dot);
    chip.appendChild(document.createTextNode(STATUS_ICON[status] + ' ' + count + ' ' + STATUS_LABEL[status]));
    chips.appendChild(chip);
  });

  var LEGEND_GLYPH = {
    source: '<svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>',
    model: '<svg width="12" height="12"><rect x="1" y="1" width="10" height="10" rx="3" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>',
    test: '<svg width="12" height="12"><path d="M6 1 11 6 6 11 1 6Z" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>',
    external: '<svg width="14" height="12"><path d="M4 1h6l3 5-3 5H4L1 6Z" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>'
  };
  var legend = document.getElementById('legend');
  Object.keys(LEGEND_GLYPH).forEach(function (kind) {
    if (kind !== 'external' && !data.nodes.some(function (n) { return n.kind === kind; })) return;
    if (kind === 'external' && !data.nodes.some(function (n) { return n.kind === 'external'; })) return;
    var item = document.createElement('span');
    item.innerHTML = LEGEND_GLYPH[kind];
    item.appendChild(document.createTextNode(kind === 'external' ? 'external step' : kind));
    legend.appendChild(item);
  });

  /* ---- tooltip ---- */
  var tooltip = document.getElementById('tooltip');
  cy.on('mouseover', 'node', function (evt) {
    var n = evt.target.data('node');
    tooltip.textContent = '';
    var name = document.createElement('div');
    name.textContent = n.label;
    var sub = document.createElement('div');
    sub.className = 'sub';
    sub.textContent = n.kind + ' \\u00b7 ' + STATUS_LABEL[n.status]
      + (n.execution_time != null ? ' \\u00b7 ' + seconds(n.execution_time) : '');
    tooltip.appendChild(name);
    tooltip.appendChild(sub);
    tooltip.style.display = 'block';
  });
  cy.on('mousemove', 'node', function (evt) {
    var e = evt.originalEvent;
    if (!e) return;
    tooltip.style.left = Math.min(e.clientX + 14, window.innerWidth - tooltip.offsetWidth - 8) + 'px';
    tooltip.style.top = (e.clientY + 14) + 'px';
  });
  function hideTooltip() { tooltip.style.display = 'none'; }
  cy.on('mouseout', 'node', hideTooltip);
  cy.on('pan zoom drag', hideTooltip);

  /* ---- side panel ---- */
  var panel = document.getElementById('panel');

  function row(dl, label, value) {
    if (value == null || value === '') return;
    var dt = document.createElement('dt');
    dt.textContent = label;
    var dd = document.createElement('dd');
    dd.textContent = String(value);
    dl.appendChild(dt);
    dl.appendChild(dd);
  }

  function section(title) {
    var h = document.createElement('h3');
    h.textContent = title;
    panel.appendChild(h);
  }

  function renderPanel(n) {
    var d = n.detail || {};
    panel.textContent = '';

    var h2 = document.createElement('h2');
    h2.textContent = n.label;
    panel.appendChild(h2);

    var badge = document.createElement('span');
    badge.className = 'badge';
    var dot = document.createElement('span');
    dot.className = 'dot';
    dot.style.background = statusColor(n.status);
    badge.appendChild(dot);
    badge.appendChild(document.createTextNode(STATUS_ICON[n.status] + ' ' + STATUS_LABEL[n.status]));
    panel.appendChild(badge);

    var dl = document.createElement('dl');
    row(dl, 'Type', d.resource_type + (d.materialized ? ' \\u00b7 ' + d.materialized : ''));
    row(dl, 'Test', d.test_type);
    row(dl, 'Column', d.column);
    row(dl, 'Relation', d.relation);
    row(dl, 'Schema', d.schema);
    row(dl, 'Execution time', seconds(n.execution_time));
    row(dl, 'Failing rows', d.failures);
    row(dl, 'Rows affected', d.rows_affected);
    row(dl, 'File', d.path);
    row(dl, 'Tags', d.tags ? d.tags.join(', ') : null);
    panel.appendChild(dl);

    if (d.timing && d.timing.length) {
      section('Timing');
      var tdl = document.createElement('dl');
      d.timing.forEach(function (step) {
        if (!step.started_at || !step.completed_at) return;
        var ms = new Date(step.completed_at) - new Date(step.started_at);
        row(tdl, step.name, (ms / 1000).toFixed(2) + 's');
      });
      panel.appendChild(tdl);
    }

    if (d.freshness) {
      section('Source freshness');
      var fdl = document.createElement('dl');
      row(fdl, 'Status', d.freshness.status);
      row(fdl, 'Max loaded at', d.freshness.max_loaded_at);
      row(fdl, 'Snapshotted at', d.freshness.snapshotted_at);
      panel.appendChild(fdl);
    }

    if (d.message) {
      section(n.status === 'error' || n.status === 'fail' ? 'Error' : 'Message');
      var msg = document.createElement('pre');
      if (n.status === 'error' || n.status === 'fail') msg.className = 'problem';
      msg.textContent = d.message;
      panel.appendChild(msg);
    }

    if (d.description) {
      section('Description');
      var desc = document.createElement('pre');
      desc.textContent = d.description;
      panel.appendChild(desc);
    }

    if (d.compiled_sql) {
      section('Compiled SQL');
      var sql = document.createElement('pre');
      sql.textContent = d.compiled_sql;
      panel.appendChild(sql);
    }
  }

  cy.on('select', 'node', function (evt) {
    renderPanel(evt.target.data('node'));
  });
  cy.on('unselect', 'node', function () {
    panel.innerHTML = '<div class="placeholder">Select a node to see its status, timing, compiled SQL and messages.</div>';
  });

  /* ---- filters ---- */
  var emptyNote = document.getElementById('empty-note');

  function applyFilter(name) {
    var keep;
    if (name === 'issues') {
      var issues = cy.nodes().filter(function (n) { return ISSUE[n.data('status')]; });
      keep = issues.union(issues.predecessors());
      emptyNote.textContent = issues.length ? '' : 'No warnings, failures or errors in this run.';
      emptyNote.style.display = issues.length ? 'none' : 'block';
      if (!issues.length) keep = cy.elements();
    } else if (name === 'tests') {
      var tests = cy.nodes('[kind="test"]');
      keep = tests.union(tests.incomers());
      emptyNote.style.display = 'none';
    } else {
      keep = cy.elements();
      emptyNote.style.display = 'none';
    }
    // Hiding a node hides its edges with it, so only nodes carry the class.
    cy.batch(function () {
      cy.nodes().removeClass('hidden');
      cy.nodes().not(keep).addClass('hidden');
    });
    var visible = cy.elements().not('.hidden');
    visible.layout(layoutOptions()).run();
  }

  Array.prototype.forEach.call(document.querySelectorAll('[data-filter]'), function (button) {
    button.addEventListener('click', function () {
      Array.prototype.forEach.call(document.querySelectorAll('[data-filter]'), function (b) {
        b.classList.remove('active');
      });
      button.classList.add('active');
      applyFilter(button.getAttribute('data-filter'));
    });
  });

  document.getElementById('fit').addEventListener('click', function () {
    cy.fit(cy.elements().not('.hidden'), 24);
  });
})();
</script>
</body>
</html>
"""
