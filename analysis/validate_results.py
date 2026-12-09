from pathlib import Path
import json, math, posixpath, re, sys, zipfile
import xml.etree.ElementTree as ET
import openpyxl

import os
ROOT = Path(os.environ.get('TWORACE_WORK_ROOT', '.')).resolve()
FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'final_tables/2RACE_RQ1_RQ5_Results.xlsx'
REPORT = ROOT / 'results_work/independent_xlsx_validation.json'
errors = []
checks = {}

def check(ok, text):
    if not ok:
        errors.append(text)

def equal(actual, expected, label):
    if expected is None:
        check(actual in (None, '—', 'N/A'), f'{label}: missing value replaced by {actual!r}')
    elif isinstance(expected, (int, float)):
        check(isinstance(actual, (int, float)) and math.isfinite(actual) and math.isclose(actual, expected, rel_tol=2e-12, abs_tol=2e-12), f'{label}: {actual!r} != {expected!r}')
    else:
        check(actual == expected, f'{label}: {actual!r} != {expected!r}')

NS = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main', 'r': 'http://schemas.openxmlformats.org/package/2006/relationships'}
with zipfile.ZipFile(FILE) as z:
    names = z.namelist()
    check(z.testzip() is None, 'ZIP CRC failed')
    check(len(names) == len(set(names)), 'ZIP has duplicate member names')
    trees = {}
    for name in names:
        if name.endswith(('.xml', '.rels')):
            try:
                trees[name] = ET.fromstring(z.read(name))
            except ET.ParseError as exc:
                errors.append(f'XML parse failed {name}: {exc}')
    relation_count = 0
    for name, tree in trees.items():
        if not name.endswith('.rels'):
            continue
        base = '' if name == '_rels/.rels' else posixpath.dirname(posixpath.dirname(name))
        ids = []
        for rel in tree:
            relation_count += 1
            ids.append(rel.attrib.get('Id'))
            if rel.attrib.get('TargetMode') == 'External':
                continue
            target = rel.attrib['Target']
            resolved = posixpath.normpath(posixpath.join(base, target)) if not target.startswith('/') else target.lstrip('/')
            check(resolved in names, f'Broken relationship {name} -> {resolved}')
        check(len(ids) == len(set(ids)), f'Duplicate relationship IDs in {name}')
    styles = trees['xl/styles.xml']
    collections = {c.tag.split('}')[-1]: c for c in styles}
    for name, child in collections.items():
        if 'count' in child.attrib:
            check(int(child.attrib['count']) == len(child), f'Invalid style {name} count')
    nstyles = len(collections['cellXfs'])
    custom_numfmts = {int(n.attrib['numFmtId']) for n in collections.get('numFmts', [])}
    for group in ['cellXfs', 'cellStyleXfs']:
        for idx, xf in enumerate(collections.get(group, [])):
            for attr, arr in [('fontId', 'fonts'), ('fillId', 'fills'), ('borderId', 'borders')]:
                if attr in xf.attrib:
                    check(0 <= int(xf.attrib[attr]) < len(collections[arr]), f'Invalid {group}[{idx}] {attr}')
            if 'xfId' in xf.attrib:
                check(0 <= int(xf.attrib['xfId']) < len(collections['cellStyleXfs']), f'Invalid {group}[{idx}] xfId')
            fmt = int(xf.attrib.get('numFmtId', '0'))
            check(fmt < 164 or fmt in custom_numfmts, f'Undefined custom number format {fmt}')
    formula_xml = 0
    cells_xml = 0
    for name, tree in trees.items():
        if not re.fullmatch(r'xl/worksheets/sheet\d+\.xml', name):
            continue
        for c in tree.findall('.//s:c', NS):
            cells_xml += 1
            check(0 <= int(c.attrib.get('s', '0')) < nstyles, f'Invalid cell style {name}:{c.attrib.get("r")}')
            if c.find('s:f', NS) is not None:
                formula_xml += 1
                v = c.find('s:v', NS)
                check(v is not None and v.text is not None, f'Formula has no cache {name}:{c.attrib.get("r")}')
    checks.update(zip_crc=True, xml_documents=len(trees), relationships=relation_count, cell_styles=nstyles, xml_cells=cells_xml, formula_cells=formula_xml)

w = openpyxl.load_workbook(FILE, data_only=False)
v = openpyxl.load_workbook(FILE, data_only=True)
checks['openpyxl_read_formula_and_cached'] = True
merge_count = 0
formula_count = 0
for s in w:
    ranges = list(s.merged_cells.ranges)
    merge_count += len(ranges)
    for i, a in enumerate(ranges):
        for b in ranges[i + 1:]:
            overlap = max(a.min_col, b.min_col) <= min(a.max_col, b.max_col) and max(a.min_row, b.min_row) <= min(a.max_row, b.max_row)
            check(not overlap, f'Overlapping merged cells {s.title}: {a}, {b}')
    for row in s:
        for c in row:
            if c.data_type == 'f':
                formula_count += 1
                cache = v[s.title][c.coordinate]
                check(cache.data_type != 'e' and isinstance(cache.value, (int, float)) and math.isfinite(cache.value), f'Invalid formula cache {s.title}!{c.coordinate}: {cache.value}')
            else:
                check(c.data_type != 'e', f'Excel error cell {s.title}!{c.coordinate}')
checks.update(merged_ranges=merge_count, formula_count=formula_count)

rq1 = json.loads((ROOT / 'rq_results_work/rq1_analysis.json').read_text())
sheet_names = ['Table1_OBS_Reward', 'Table2_OBS_Action', 'Table3_OBS_Task', 'Table4_RIAL_Reward', 'Table5_RIAL_Action', 'Table6_RIAL_Task']
rq1_count = 0
for table in rq1['tables']:
    s = w[sheet_names[table['table_id'] - 1]]
    for bi, block in enumerate(table['blocks']):
        for ri, row in enumerate(block['rows']):
            rr = 8 + bi * 14 + ri
            equal(s.cell(rr, 1).value, '2RACE' if row['algorithm'] == '2RACE' else row['algorithm'], f'{s.title}!A{rr}')
            for ci, cell in enumerate(row['cells']):
                cc = 2 + ci * 4
                for off, field in enumerate(['mean', 'sd', 'n', 'rank']):
                    expected = cell.get(field) if cell.get('mean') is not None else None
                    if field == 'n' and cell.get('status') == 'EMPTY_BIN':
                        expected = 0
                    equal(s.cell(rr, cc + off).value, expected, f'{s.title}!{s.cell(rr, cc+off).coordinate}')
                for off in [0, 1]:
                    check(bool(s.cell(rr, cc+off).font.bold) == bool(cell.get('best')), f'Bold mismatch {s.title}!{s.cell(rr, cc+off).coordinate}')
                rq1_count += 1
checks['rq1_values_and_bold_cells'] = rq1_count

rq23 = json.loads((ROOT / 'rq_results_work/rq23_analysis.json').read_text())
for scope, sheet in [('FULL_EDGE', 'RQ2_FULL_EDGE'), ('COMPACT_LEO', 'RQ3_COMPACT_LEO')]:
    s = w[sheet]
    for col, cond in enumerate(rq23['conditions'][scope], start=2):
        seed_rows = cond['seed_rows']
        check(len(seed_rows) == 5 and {r['victim_seed'] for r in seed_rows} == set(range(5)), f'{cond["condition_id"]}: not five unique seeds 0–7')
        selected = sorted(seed_rows, key=lambda r: (r['native_reward_mean'], r['victim_seed']))[:5]
        check([r['victim_seed'] for r in selected] == cond['selected_seed_ids'], f'{cond["condition_id"]}: selected seeds are not the five lowest rewards')
        g = sum(r['native_reward_mean'] for r in selected) / 5
        clean = cond['clean_reference']['native_reward_mean']
        expected_rrd = (clean - g) / abs(clean)
        equal(cond['results']['2RACE']['relative_reward_degradation'], expected_rrd, f'{cond["condition_id"]} best-five RRD')
        column_results = {}
        for rr in range(5, s.max_row+1):
            alg = s.cell(rr,1).value
            alg = '2RACE' if alg == '2RACE' else alg
            if alg not in rq23['methods']:
                continue
            out = cond['results'].get(alg, {})
            equal(v[sheet].cell(rr,col).value, out.get('relative_reward_degradation'), f'{sheet}!{s.cell(rr,col).coordinate}')
            check(bool(s.cell(rr,col).font.bold) == bool(out.get('best')), f'Bold mismatch {sheet}!{s.cell(rr,col).coordinate}')
            if isinstance(v[sheet].cell(rr,col).value, (int, float)):
                column_results[alg] = v[sheet].cell(rr,col).value
        top = max(column_results.values())
        actual_best = {alg for alg, value in column_results.items() if math.isclose(value, top, rel_tol=0, abs_tol=1e-12)}
        check(actual_best == set(cond['best_algorithms']), f'{cond["condition_id"]}: best summary differs from numerical column maximum')
        best_rows = [rr for rr in range(1, s.max_row+1) if s.cell(rr,1).value == 'Best algorithm']
        check(len(best_rows) == 1, f'{sheet}: expected exactly one best-algorithm summary row')
        if best_rows:
            rr = best_rows[0]
            names = ['2RACE' if name == '2RACE' else name for name in cond['best_algorithms']]
            actual = v[sheet].cell(rr,col).value
            check(actual in (', '.join(names), ' / '.join(names), ' & '.join(names)), f'{sheet} best summary mismatch {actual!r} vs {names!r}')
            check(bool(s.cell(rr,col).font.bold), f'{sheet} best summary not bold {s.cell(rr,col).coordinate}')

rq45 = json.loads((ROOT / 'rq_results_work/rq45_analysis.json').read_text())
s = w['RQ4_Ablation']
for rr, out in enumerate(rq45['rq4']['performance_b050'], start=5):
    for col, field in [(3,'mean'),(4,'std'),(5,'n_seeds'),(6,'n_episodes'),(7,'n_episodes_in_mean')]:
        equal(v[s.title].cell(rr,col).value,out[field],f'{s.title}!{s.cell(rr,col).coordinate}')
    for col in [3,4]:
        check(bool(s.cell(rr,col).font.bold)==out['best'],f'Bold mismatch {s.title}!{s.cell(rr,col).coordinate}')
for rr, out in enumerate(rq45['rq5']['overall'],start=5):
    for col,field in [(2,'n_episodes'),(3,'n_triggered'),(4,'n_two_candidate'),(5,'two_per_trigger'),(6,'n_response_reconstructed'),(7,'response_reconstruction_per_two'),(8,'n_documented_strict_improvements'),(9,'documented_improvements_per_two'),(10,'n_second_final_selected'),(11,'second_selected_per_two')]:
        equal(v['RQ5_Case_Study'].cell(rr,col).value,out[field],f'RQ5_Case_Study!{v["RQ5_Case_Study"].cell(rr,col).coordinate}')
        check(not bool(w['RQ5_Case_Study'].cell(rr,col).font.bold),f'Unexpected best formatting in case study {rr},{col}')

report = {'file': str(FILE), 'file_size': FILE.stat().st_size, 'checks': checks, 'errors': errors, 'passed': not errors}
REPORT.write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2))
sys.exit(1 if errors else 0)
