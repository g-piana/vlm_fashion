"""
Label review tool — local web app for reviewing and correcting VLM drafts.

Loads a draft JSON from infer.py, serves a browser UI where you can see
each image alongside its description and tags, edit them, and export
corrected labels in the training format.

Usage:
    python scripts/review_labels.py \
        --drafts outputs/shoes_women_draft.json \
        --category shoes_women \
        --port 8501

    Then open http://localhost:8501 in your browser.

Controls:
    - Edit description text directly
    - Edit each tag field (dropdowns for enum, text input for free-form)
    - Mark as "skip" to exclude from training
    - Save progress at any time (auto-saves on navigate)
    - Export final labels.json when done
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# Add scripts dir to path for category_config import
sys.path.insert(0, str(Path(__file__).resolve().parent))
from category_config import load_category_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


def load_vocabularies(category: str) -> dict:
    """Extract all enum/list values from a category config for dropdowns."""
    config = load_category_config(category)
    vocabs = {}

    # Taxonomy
    taxonomy = config.get("taxonomy", {})
    all_categories = list(taxonomy.keys())
    all_subcategories = []
    for subcats in taxonomy.values():
        all_subcategories.extend(subcats)
    vocabs["_taxonomy"] = taxonomy
    vocabs["_categories"] = all_categories
    vocabs["_subcategories"] = sorted(set(all_subcategories))
    # list-typed attributes -> multi-select chips; allowed keys -> strip typos on export
    vocabs["_multi"] = [
        n for n, s in config.get("attributes", {}).items()
        if isinstance(s, dict) and s.get("type") == "list"
    ]
    vocabs["_allowed_keys"] = ["category", "subcategory"] + list(config.get("attributes", {}).keys())

    # Attributes
    for name, spec in config.get("attributes", {}).items():
        if isinstance(spec, dict):
            vals = spec.get("values")
            if isinstance(vals, list):
                vocabs[name] = vals
            elif isinstance(vals, str) and vals.startswith("same_as:"):
                ref = vals.replace("same_as:", "")
                if ref in vocabs:
                    vocabs[name] = vocabs[ref]

    return vocabs


def build_html(drafts: list[dict], vocabs: dict, category: str, save_path: str) -> str:
    """Build the single-page review app HTML."""
    drafts_json = json.dumps(drafts, ensure_ascii=False)
    vocabs_json = json.dumps(vocabs, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Label Review — {category}</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #1a1a2e; color: #eee; padding: 0; }}

.header {{ background: #16213e; padding: 12px 24px; display: flex;
           justify-content: space-between; align-items: center;
           position: sticky; top: 0; z-index: 100; border-bottom: 1px solid #333; }}
.header h1 {{ font-size: 18px; color: #a8d8ea; }}
.header .info {{ font-size: 14px; color: #888; }}
.header .actions {{ display: flex; gap: 8px; }}

.btn {{ padding: 8px 16px; border: none; border-radius: 6px; cursor: pointer;
        font-size: 13px; font-weight: 600; }}
.btn-primary {{ background: #4a9eff; color: #fff; }}
.btn-primary:hover {{ background: #3a8eef; }}
.btn-danger {{ background: #e74c3c; color: #fff; }}
.btn-danger:hover {{ background: #c0392b; }}
.btn-success {{ background: #27ae60; color: #fff; }}
.btn-success:hover {{ background: #219a52; }}
.btn-secondary {{ background: #444; color: #ccc; }}
.btn-secondary:hover {{ background: #555; }}
.btn-skip {{ background: #e67e22; color: #fff; }}
.btn-skip.active {{ background: #c0392b; }}

.nav {{ display: flex; gap: 4px; align-items: center; }}
.nav .btn {{ padding: 8px 12px; }}
.counter {{ font-size: 14px; color: #aaa; margin: 0 8px; min-width: 80px; text-align: center; }}

.main {{ display: grid; grid-template-columns: 1fr 1fr; height: calc(100vh - 52px); }}

.image-panel {{ background: #111; display: flex; align-items: center;
                justify-content: center; overflow: hidden; padding: 16px; }}
.image-panel img {{ max-width: 100%; max-height: calc(100vh - 84px); object-fit: contain; }}

.edit-panel {{ padding: 20px; overflow-y: auto; height: calc(100vh - 52px); }}

.field-group {{ margin-bottom: 16px; }}
.field-group label {{ display: block; font-size: 12px; font-weight: 600;
                      color: #a8d8ea; margin-bottom: 4px; text-transform: uppercase;
                      letter-spacing: 0.5px; }}
.field-group textarea {{ width: 100%; background: #16213e; border: 1px solid #333;
                         color: #eee; padding: 10px; border-radius: 6px; font-size: 14px;
                         line-height: 1.5; resize: vertical; font-family: inherit; }}
.field-group select {{ width: 100%; background: #16213e; border: 1px solid #333;
                       color: #eee; padding: 8px; border-radius: 6px; font-size: 13px; }}
.field-group input[type="text"] {{ width: 100%; background: #16213e; border: 1px solid #333;
                                   color: #eee; padding: 8px; border-radius: 6px; font-size: 13px; }}

.tags-section {{ border-top: 1px solid #333; padding-top: 16px; margin-top: 8px; }}
.tags-section h3 {{ font-size: 14px; color: #a8d8ea; margin-bottom: 12px; }}

.tag-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}

.multi-select {{ display: flex; flex-wrap: wrap; gap: 4px; margin-top: 4px; }}
.multi-select .chip {{ padding: 3px 10px; border-radius: 12px; font-size: 12px;
                       cursor: pointer; border: 1px solid #444; background: #16213e; color: #aaa;
                       transition: all 0.15s; user-select: none; }}
.multi-select .chip.selected {{ background: #4a9eff; color: #fff; border-color: #4a9eff; }}

.status-bar {{ position: fixed; bottom: 0; left: 0; right: 0; background: #16213e;
               border-top: 1px solid #333; padding: 8px 24px; display: flex;
               justify-content: space-between; font-size: 12px; color: #888; }}

.progress-bar {{ height: 3px; background: #333; position: fixed; bottom: 32px; left: 0; right: 0; }}
.progress-fill {{ height: 100%; background: #4a9eff; transition: width 0.3s; }}

.skipped {{ opacity: 0.4; }}
.filename {{ font-size: 16px; color: #f0a1bf; margin-top: 4px; margin-bottom: 8px;
            font-weight: 600; word-break: break-all; }}
</style>
</head>
<body>

<div class="header">
  <h1>Label Review — {category}</h1>
  <div class="nav">
    <input id="filterInput" type="text" placeholder="filter: pump, d'orsay, -wedge" onchange="applyFilter()"
           style="width:210px;padding:6px 8px;border-radius:6px;border:1px solid #444;background:#0f1a30;color:#eee;font-size:12px;" />
    <label style="font-size:12px;color:#aaa;white-space:nowrap;margin-right:8px;">
      <input type="checkbox" id="filterNew" onchange="applyFilter()" /> unreviewed</label>
    <button class="btn btn-secondary" onclick="navigate(-1)">← Prev</button>
    <span class="counter" id="counter">1 / 0</span>
    <button class="btn btn-secondary" onclick="navigate(1)">Next →</button>
  </div>
  <div class="actions">
    <button class="btn btn-skip" id="skipBtn" onclick="toggleSkip()">Skip</button>
    <button class="btn btn-primary" onclick="saveProgress()">Save Progress</button>
    <button class="btn btn-success" onclick="exportLabels()">Export labels.json</button>
  </div>
</div>

<div class="main">
  <div class="image-panel">
    <img id="productImage" src="" alt="Product image" />
  </div>
  <div class="edit-panel" id="editPanel"></div>
</div>

<div class="progress-bar"><div class="progress-fill" id="progressFill"></div></div>
<div class="status-bar">
  <span id="statusLeft">Loading...</span>
  <span id="statusRight"></span>
</div>

<script>
const DRAFTS = {drafts_json};
const VOCABS = {vocabs_json};
const CATEGORY = "{category}";
const SAVE_PATH = "{save_path}";

let currentIdx = 0;
let visible = [];
let reviewed = new Set();

// Saved progress belongs to ONE drafts file: the key contains a hash of its image
// list, and items are matched by image filename, never by position. Another batch
// (or another run with different images) can therefore never pick this state up.
const imgName = (d) => String((d && d.image) || '').split('/').pop();
function hashStr(s) {{
  let h = 5381;
  for (let i = 0; i < s.length; i++) {{ h = ((h << 5) + h + s.charCodeAt(i)) | 0; }}
  return (h >>> 0).toString(36);
}}
const draftSig = hashStr(DRAFTS.map(imgName).join('|'));
const savedKey = 'review2_' + CATEGORY + '_' + draftSig;
try {{
  if (new URLSearchParams(window.location.search).has('fresh')) {{
    localStorage.removeItem(savedKey);
    console.log('fresh start: saved progress for this drafts file deleted');
  }} else {{
    const saved = new URLSearchParams(window.location.search).has('resume') ? localStorage.getItem(savedKey) : null;
    if (saved) {{
      const byImage = new Map(JSON.parse(saved).filter(s => s.image).map(s => [s.image, s]));
      let restored = 0;
      DRAFTS.forEach((d, i) => {{
        const s = byImage.get(imgName(d));
        if (!s) return;
        d.description = s.description ?? d.description;
        d.tags = s.tags ?? d.tags;
        d._skip = s._skip ?? false;
        if (s._reviewed) reviewed.add(i);
        restored++;
      }});
      console.log('restored ' + restored + ' / ' + DRAFTS.length + ' items from saved progress');
    }}
  }}
}} catch(e) {{}}

// ── Filter: only some items are visited; Export / Save still cover ALL items ──
function applyFilter() {{
  saveCurrent();
  const raw = (document.getElementById('filterInput').value || '').toLowerCase();
  const newOnly = document.getElementById('filterNew').checked;
  const terms = raw.split(',').map(s => s.trim()).filter(Boolean);
  const inc = terms.filter(t => !t.startsWith('-'));
  const exc = terms.filter(t => t.startsWith('-')).map(t => t.slice(1).trim()).filter(Boolean);
  const active = inc.length > 0 || exc.length > 0 || newOnly;
  visible = [];
  if (active) {{
    DRAFTS.forEach((d, i) => {{
      const t = d.tags || {{}};
      const hay = [t.subcategory, t.category, String(d.image || '').split('/').pop(), JSON.stringify(t)].join(' ').toLowerCase();
      if (newOnly && reviewed.has(i)) return;
      if (exc.some(x => hay.includes(x))) return;
      if (inc.length && !inc.some(x => hay.includes(x))) return;
      visible.push(i);
    }});
    if (visible.length && !visible.includes(currentIdx)) {{
      currentIdx = visible.find(i => i >= currentIdx);
      if (currentIdx === undefined) currentIdx = visible[0];
    }}
  }}
  render();
  if (active && !visible.length) {{
    document.getElementById('counter').textContent = '0 matches';
  }}
}}

function navigate(delta) {{
  saveCurrent();
  const vis = visible.length ? visible : DRAFTS.map((_, i) => i);
  let pos = vis.indexOf(currentIdx);
  if (pos < 0) pos = 0;
  currentIdx = vis[Math.max(0, Math.min(vis.length - 1, pos + delta))];
  render();
}}

function render() {{
  const item = DRAFTS[currentIdx];
  if (!item) return;

  // Image — try multiple path resolutions for WSL/Windows
  const imgPath = item.image || '';
  document.getElementById('productImage').src = '/image?path=' + encodeURIComponent(imgPath);

  // Counter
  document.getElementById('counter').textContent =
    (visible.length
      ? `${{visible.indexOf(currentIdx) + 1}} / ${{visible.length}} (of ${{DRAFTS.length}})`
      : `${{currentIdx + 1}} / ${{DRAFTS.length}}`);

  // Skip button
  const skipBtn = document.getElementById('skipBtn');
  skipBtn.textContent = item._skip ? 'Unskip' : 'Skip';
  skipBtn.className = 'btn btn-skip' + (item._skip ? ' active' : '');

  // Build edit panel
  const panel = document.getElementById('editPanel');
  panel.className = 'edit-panel' + (item._skip ? ' skipped' : '');

  let html = '';

  // Filename
    html += `<div class="filename">${{imgPath.split('/').pop().replace(/\\.[^.]+$/, '')}}</div>`;

  // Description
  html += `<div class="field-group">
    <label>Description</label>
    <textarea id="descField" rows="4">${{escHtml(item.description || '')}}</textarea>
  </div>`;

  // Tags section
  html += '<div class="tags-section"><h3>Tags</h3><div class="tag-grid">';

  const tags = item.tags || {{}};

  // Category + subcategory (special: linked dropdowns)
  html += buildTaxonomySelect(tags.category, tags.subcategory);
  // category + subcategory are chosen together (see buildTaxonomySelect)
  // (single linked select above)

  // All other attributes
  const skip = new Set(['category', 'subcategory']);
  for (const [name, spec] of Object.entries(VOCABS)) {{
    if (name.startsWith('_') || skip.has(name)) continue;
    if (!Array.isArray(spec)) continue;

    const val = tags[name];
    if ((VOCABS._multi || []).includes(name)) {{
      html += buildMultiSelect(name, Array.isArray(val) ? val : (val ? [val] : []), spec);
    }} else {{
      html += buildSelect(name, Array.isArray(val) ? (val[0] ?? null) : val, spec) +
        ((Array.isArray(val) && val.length > 1)
          ? '<div style="color:#e67e22;font-size:12px;grid-column:1/-1">' + escHtml(name) +
            ': the draft had several values (' + escHtml(val.join(', ')) +
            '); only the first is kept. Check the secondary fields.</div>'
          : '');
    }}
  }}

  // style_tags as free text (comma-separated)
  if (!VOCABS.style_tags) {{
    const stVal = Array.isArray(tags.style_tags) ? tags.style_tags.join(', ') : (tags.style_tags || '');
    html += `<div class="field-group">
      <label>style_tags</label>
      <input type="text" id="tag_style_tags" value="${{escHtml(stVal)}}"
             placeholder="comma-separated tags" />
    </div>`;
  }}

  html += '</div></div>';
  panel.innerHTML = html;

  // Wire category change to update subcategory dropdown
  const catSelect = document.getElementById('tag_category');
  if (catSelect) {{
    catSelect.addEventListener('change', () => {{
      const newCat = catSelect.value;
      const subSelect = document.getElementById('tag_subcategory');
      if (subSelect) {{
        const newSubcats = VOCABS._taxonomy[newCat] || [];
        subSelect.innerHTML = '<option value="">(none)</option>' +
          newSubcats.map(s => `<option value="${{s}}">${{s}}</option>`).join('');
      }}
    }});
  }}

  // Progress
  const pct = (reviewed.size / DRAFTS.length * 100);
  document.getElementById('progressFill').style.width = pct + '%';
  document.getElementById('statusLeft').textContent =
    `${{reviewed.size}} reviewed, ${{DRAFTS.filter(d => d._skip).length}} skipped`;
  document.getElementById('statusRight').textContent =
    `${{DRAFTS.length - reviewed.size}} remaining`;
}}

function pickTaxonomy(el) {{
  const box = document.getElementById('taxonomy_chips');
  box.querySelectorAll('.tax-chip').forEach(c => c.classList.remove('selected'));
  box.querySelectorAll('.tax-cat').forEach(t => t.classList.toggle('active', t.dataset.cat === el.dataset.cat));
  el.classList.add('selected');
  box.dataset.value = el.dataset.value;
}}

function buildTaxonomySelect(cat, sub) {{
  // Categories as titles, subcategories as single-choice chips. Picking a chip
  // sets category + subcategory together, so an invalid pair cannot be created.
  if (!document.getElementById('taxStyle')) {{
    const st = document.createElement('style');
    st.id = 'taxStyle';
    st.textContent =
      '.tax-cat {{ font-size: 12px; font-weight: 600; color: #7f8ea3; text-transform: uppercase; letter-spacing: 0.5px; margin: 12px 0 4px; }}' +
      '.tax-cat.active {{ color: #a8d8ea; }}' +
      '.tax-chips {{ display: flex; flex-wrap: wrap; gap: 4px; }}' +
      '.tax-chip {{ padding: 3px 10px; border-radius: 12px; font-size: 12px; cursor: pointer; border: 1px solid #444; background: #16213e; color: #aaa; user-select: none; transition: all 0.15s; }}' +
      '.tax-chip.selected {{ background: #4a9eff; color: #fff; border-color: #4a9eff; }}';
    document.head.appendChild(st);
  }}
  const tax = VOCABS._taxonomy || {{}};
  let cur = '';
  let msg = '';
  if (sub) {{
    const owners = Object.keys(tax).filter(c => tax[c].includes(sub));
    if (cat && tax[cat] && tax[cat].includes(sub)) {{
      cur = cat + '||' + sub;
    }} else if (owners.length === 1) {{
      cur = owners[0] + '||' + sub;
      if (cat) msg = 'Draft category ' + escHtml(String(cat)) + ' was corrected from the subcategory.';
    }}
  }} else if (cat && tax[cat] && tax[cat].length === 0) {{
    cur = cat + '||';
  }}
  if (!cur && (cat || sub)) {{
    msg = 'Draft had ' + escHtml(String(cat)) + ' / ' + escHtml(String(sub)) + ' (not a valid pair): pick the subcategory.';
  }}
  let html = '<div class="field-group" style="grid-column: 1 / -1"><label>category / subcategory</label>' +
             '<div id="taxonomy_chips" data-value="' + escHtml(cur) + '">';
  for (const [c, subs] of Object.entries(tax)) {{
    const active = cur.split('||')[0] === c ? ' active' : '';
    const title = c.replace(/-(women|men)$/, '').replace(/-/g, ' ');
    html += '<div class="tax-cat' + active + '" data-cat="' + escHtml(c) + '">' + escHtml(title) + '</div><div class="tax-chips">';
    for (const s of (subs.length ? subs : [''])) {{
      const v = c + '||' + s;
      html += '<span class="tax-chip' + (v === cur ? ' selected' : '') + '" data-cat="' + escHtml(c) +
              '" data-value="' + escHtml(v) + '" onclick="pickTaxonomy(this)">' + escHtml(s || '(no subcategory)') + '</span>';
    }}
    html += '</div>';
  }}
  html += '</div>' + (msg ? '<div style="color:#e67e22;font-size:12px;margin-top:6px">' + msg + '</div>' : '') + '</div>';
  return html;
}}

function buildSelect(name, value, options) {{
  const opts = ['<option value="">(none)</option>'].concat(
    (options || []).map(o => {{
      const sel = (String(o) === String(value)) ? ' selected' : '';
      return `<option value="${{o}}"${{sel}}>${{o}}</option>`;
    }})
  );
  return `<div class="field-group">
    <label>${{name}}</label>
    <select id="tag_${{name}}">${{opts.join('')}}</select>
  </div>`;
}}

function buildMultiSelect(name, selected, options) {{
  const selSet = new Set((selected || []).map(String));
  const chips = (options || []).map(o => {{
    const cls = selSet.has(String(o)) ? 'chip selected' : 'chip';
    return `<span class="${{cls}}" data-field="${{name}}" data-value="${{o}}"
                  onclick="toggleChip(this)">${{o}}</span>`;
  }}).join('');
  return `<div class="field-group">
    <label>${{name}}</label>
    <div class="multi-select" id="tag_${{name}}">${{chips}}</div>
  </div>`;
}}

function toggleChip(el) {{
  el.classList.toggle('selected');
}}

function saveCurrent() {{
  const item = DRAFTS[currentIdx];
  if (!item) return;

  // Read description
  const descEl = document.getElementById('descField');
  if (descEl) item.description = descEl.value.trim();

  // Read tags
  if (!item.tags) item.tags = {{}};

  // Enum selects
  document.querySelectorAll('.edit-panel select').forEach(sel => {{
    const name = sel.id.replace('tag_', '');
    if (sel.id === 'taxonomy_select') {{
      const parts = (sel.value || '').split('||');
      item.tags.category = parts[0] || null;
      item.tags.subcategory = parts[1] || null;
      return;
    }}
    item.tags[name] = sel.value || null;
  }});

  // Category / subcategory (single-choice chips)
  const taxBox = document.getElementById('taxonomy_chips');
  if (taxBox) {{
    const parts = (taxBox.dataset.value || '').split('||');
    item.tags.category = parts[0] || null;
    item.tags.subcategory = parts[1] || null;
  }}

  // Multi-selects (chips)
  document.querySelectorAll('.edit-panel .multi-select').forEach(container => {{
    const name = container.id.replace('tag_', '');
    item.tags[name] = Array.from(container.querySelectorAll('.chip.selected'))
      .map(c => c.dataset.value);
  }});

  // Free text inputs
  document.querySelectorAll('.edit-panel input[type="text"]').forEach(inp => {{
    const name = inp.id.replace('tag_', '');
    if (name === 'style_tags') {{
      item.tags[name] = inp.value.split(',').map(s => s.trim()).filter(Boolean);
    }} else {{
      item.tags[name] = inp.value.trim() || null;
    }}
  }});

  reviewed.add(currentIdx);
}}

function toggleSkip() {{
  DRAFTS[currentIdx]._skip = !DRAFTS[currentIdx]._skip;
  render();
}}

function saveProgress() {{
  saveCurrent();
  const data = DRAFTS.map((d, i) => ({{
    description: d.description,
    tags: d.tags,
    _skip: d._skip || false,
    _reviewed: reviewed.has(i),
    image: imgName(d),
  }}));
  localStorage.setItem(savedKey, JSON.stringify(data));

  // Also save to server
  fetch('/save', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify(DRAFTS),
  }});
  document.getElementById('statusLeft').textContent = 'Progress saved!';
  setTimeout(render, 1500);
}}

function exportLabels() {{
  saveCurrent();
  const allowedKeys = new Set(VOCABS._allowed_keys || []);
  const exportable = DRAFTS.filter(d => !d._skip && d.description);
  exportable.forEach(d => {{
    if (d.tags && allowedKeys.size) {{
      Object.keys(d.tags).forEach(k => {{ if (!allowedKeys.has(k)) delete d.tags[k]; }});
      const multiKeys = new Set(VOCABS._multi || []);
      Object.keys(d.tags).forEach(k => {{
        if (k === 'category' || k === 'subcategory') return;
        const v = d.tags[k];
        if (multiKeys.has(k)) {{
          if (v === null || v === undefined) d.tags[k] = [];
          else if (!Array.isArray(v)) d.tags[k] = [v];
        }} else if (Array.isArray(v) && v.length <= 1) {{
          d.tags[k] = v.length ? v[0] : null;
        }}
      }});
    }}
  }});
  const badItems = exportable.filter(d => {{
    const t = d.tags || {{}};
    const subs = (VOCABS._taxonomy || {{}})[t.category];
    if (!subs) return true;
    if (subs.length === 0) return !!t.subcategory;
    return !subs.includes(t.subcategory);
  }});
  if (badItems.length) {{
    alert('Cannot export: missing or invalid category/subcategory in ' + badItems.length +
          ' item(s):\\n' + badItems.slice(0, 15).map(d => d.image.split('/').pop()).join('\\n'));
    return;
  }}
  const labels = DRAFTS
    .filter(d => !d._skip && d.description)
    .map(d => ({{
      image: d.image.split('/').pop(),
      category_config: d.category_config || CATEGORY,
      image_type: d.image_type || 'product',
      ...(d.gender ? {{ gender: d.gender }} : {{}}),
      description: d.description,
      tags: d.tags,
    }}));

  fetch('/export', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify(labels),
  }}).then(r => r.json()).then(data => {{
    document.getElementById('statusLeft').textContent =
      `Exported ${{labels.length}} labels to ${{data.path}}`;
  }});
}}

function escHtml(s) {{
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
          .replace(/"/g,'&quot;');
}}

// optional: open the page with ?filter=pump,d'orsay
try {{
  const f = new URLSearchParams(window.location.search).get('filter');
  if (f) {{ document.getElementById('filterInput').value = f; applyFilter(); }}
}} catch(e) {{}}

// Keyboard navigation
document.addEventListener('keydown', (e) => {{
  if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowLeft') navigate(-1);
  if (e.key === 'ArrowRight') navigate(1);
  if (e.key === 's' && (e.ctrlKey || e.metaKey)) {{ e.preventDefault(); saveProgress(); }}
}});

render();
</script>
</body>
</html>"""


class ReviewHandler(SimpleHTTPRequestHandler):
    """HTTP handler for the review tool."""

    html_content: str = ""
    progress_path: Path = Path("outputs") / "review_progress.json"
    drafts: list = []
    export_dir: Path = Path("data/raw/labels")
    category: str = "shoes_women"
    batch_name: str = "batch01"
    
    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(self.html_content.encode("utf-8"))

        elif parsed.path == "/image":
            params = parse_qs(parsed.query)
            img_path = params.get("path", [""])[0]
            self._serve_image(img_path)

        else:
            self.send_error(404)

    def do_POST(self):
        content_len = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_len)

        if self.path == "/save":
            data = json.loads(body)
            save_path = self.progress_path
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True}).encode())

        elif self.path == "/export":
            labels = json.loads(body)
            self.export_dir.mkdir(parents=True, exist_ok=True)
            batch_name: str = "batch01"
            export_path = self.export_dir / f"{self.category}_{self.batch_name}.json"
            with open(export_path, "w", encoding="utf-8") as f:
                json.dump(labels, f, indent=2, ensure_ascii=False)
            log.info("Exported %d labels to %s", len(labels), export_path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True, "path": str(export_path)}).encode())

        else:
            self.send_error(404)

    def _serve_image(self, img_path: str):
        path = Path(img_path)
        if not path.exists():
            self.send_error(404, f"Image not found: {img_path}")
            return

        if not path.exists():
            self.send_error(404, f"Image not found: {img_path}")
            return

        suffix = path.suffix.lower()
        content_types = {
            ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".webp": "image/webp",
            ".gif": "image/gif",
        }
        ct = content_types.get(suffix, "application/octet-stream")

        self.send_response(200)
        self.send_header("Content-Type", ct)
        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        with open(path, "rb") as f:
            self.wfile.write(f.read())

    def log_message(self, format, *args):
        # Suppress per-request logging noise
        if "/image" not in str(args):
            log.info(format, *args)


def main():
    parser = argparse.ArgumentParser(description="Label review tool")
    parser.add_argument("--drafts", type=Path, required=True,
                        help="Draft JSON from infer.py")
    parser.add_argument("--category", type=str, default="shoes_women")
    parser.add_argument("--export-dir", type=Path, default=Path("data/raw/labels"))
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--batch-name", type=str, default=None,
                    help="Output filename stem, e.g. batch02. Defaults to batch01.")
    parser.add_argument("--resume", action="store_true", help="restore saved progress (off by default: saved progress can be stale)")
    args = parser.parse_args()

    with open(args.drafts, encoding="utf-8") as f:
        drafts = json.load(f)
    log.info("Loaded %d draft items from %s", len(drafts), args.drafts)

    # Saved progress belongs to ONE drafts file (progress file named after it) and
    # is matched to items by image filename, so it can never land on other images.
    progress_path = Path("outputs") / f"{Path(args.drafts).stem}_review_progress.json"
    ReviewHandler.progress_path = progress_path
    if args.resume and progress_path.exists():
        with open(progress_path, encoding="utf-8") as f:
            saved = json.load(f)
        by_image = {Path(s.get("image", "")).name: s for s in saved if s.get("image")}
        restored = 0
        for i, d in enumerate(drafts):
            s = by_image.get(Path(d.get("image", "")).name)
            if s:
                drafts[i] = s
                restored += 1
        log.info("Restored %d/%d items from %s", restored, len(drafts), progress_path)

    vocabs = load_vocabularies(args.category)
    log.info("Loaded vocabularies for %s: %d fields", args.category, len(vocabs))

    html = build_html(drafts, vocabs, args.category, str(args.export_dir))

    # Configure handler
    ReviewHandler.html_content = html
    ReviewHandler.drafts = drafts
    ReviewHandler.export_dir = args.export_dir
    ReviewHandler.category = args.category
    ReviewHandler.batch_name = args.batch_name or "batch01"
    
    server = HTTPServer(("0.0.0.0", args.port), ReviewHandler)
    log.info("Review tool running at http://localhost:%d", args.port)
    log.info("  Category: %s", args.category)
    log.info("  Items: %d", len(drafts))
    log.info("  Export dir: %s", args.export_dir)
    log.info("  Keyboard: ← → navigate, Ctrl+S save")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Shutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
