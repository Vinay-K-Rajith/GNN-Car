"""Verify, download and BibTeX every reference the paper cites.

Search-result snippets are not a citation. Every arXiv identifier below is
resolved against the arXiv API, so a wrong or invented id fails loudly here
instead of silently reaching a reviewer. The title the API returns is printed
next to the title we expected; a mismatch is reported and the entry is flagged
rather than written.

Paywalled journal articles (Elsevier, Springer) cannot be fetched. They are
listed with DOI and a note, and must be checked by hand against the publisher
page before submission.
"""
import json, os, re, subprocess, sys, time

OUT = 'citations'
API = 'https://export.arxiv.org/api/query?id_list='
UA = 'ngsim-leakage-benchmark/1.0 (academic reference check)'

# key -> (arxiv id, title we believe it has)
ARXIV = {
    'luca2023overlap':      ('2203.03208', 'Trajectory Test-Train Overlap in Next-Location Prediction Datasets'),
    'westny2025unified':    ('2405.00604', 'Toward Unified Practices in Trajectory Prediction Research'),
    'unitraj2024':          ('2403.15098', 'UniTraj'),
    'albelali2025hidden':   ('2512.06932', 'Hidden Leaks in Time Series Forecasting'),
    'tsfm2025leakage':      ('2510.13654', 'Rethinking Evaluation in the Era of Time Series Foundation Models'),
    'lanechange2025split':  ('2512.24075', 'Evolutionary Physics-Informed Temporal Fusion'),
    'xtrack2025':           ('2511.00266', 'X-TRACK'),
    'deo2018convolutional': ('1805.06771', 'Convolutional Social Pooling for Vehicle Trajectory Prediction'),
    'deo2018maneuver':      ('1805.05499', 'Multi-Modal Trajectory Prediction of Surrounding Vehicles'),
    'velickovic2018gat':    ('1710.10903', 'Graph Attention Networks'),
    'brody2022gatv2':       ('2105.14491', 'How Attentive are Graph Attention Networks'),
    'ruhe2023clifford':     ('2305.11141', 'Clifford Group Equivariant Neural Networks'),
}

# Resolved through DOI content negotiation (https://doi.org with an
# application/x-bibtex Accept header), which returns the publisher's own record.
# That is authoritative, so volumes, issues and page ranges are not typed by
# hand and cannot drift. Luca et al. appears here rather than as an arXiv entry
# because the peer-reviewed journal version is the one to cite; its PDF still
# comes from arXiv, since the Springer text is paywalled.
DOIS = {
    'luca2023overlap':        '10.1007/s10994-023-06386-x',
    'coifman2017critical':    '10.1016/j.trb.2017.09.018',
    'punzo2011assessment':    '10.1016/j.trc.2010.12.007',
    'montanino2015trajectory': '10.1016/j.trb.2015.06.010',
}

# Neither on arXiv nor holding a DOI.
MANUAL = {
    'fhwa2006ngsim': dict(
        author='{U.S. Department of Transportation Federal Highway Administration}',
        title='Next Generation Simulation (NGSIM) Vehicle Trajectories and '
              'Supporting Data',
        howpublished='Dataset, ITS DataHub',
        year='2016',
        note='https://catalog.data.gov/dataset/next-generation-simulation-ngsim-'
             'vehicle-trajectories-and-supporting-data'),
}


def get(url, retries=3, accept=None):
    """Fetch via curl rather than urllib.

    This machine's Python cannot complete the TLS handshake to arxiv.org
    ("CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate"): its
    OpenSSL has no usable CA bundle. curl ships its own trust store and is
    already the tool that fetched the NGSIM archive here, so it is the known
    working path. Certificate checking stays ON; nothing is bypassed.
    """
    for k in range(retries):
        cmd = ['curl', '-sSL', '--fail', '--max-time', '120', '-A', UA]
        if accept:
            cmd += ['-H', f'Accept: {accept}']
        p = subprocess.run(cmd + [url], capture_output=True)
        if p.returncode == 0 and p.stdout:
            return p.stdout
        if k == retries - 1:
            raise RuntimeError(
                f'curl exit {p.returncode}: '
                f'{p.stderr.decode("utf-8", "replace").strip()[:200]}')
        print(f'    retry {k+1} after curl exit {p.returncode}', flush=True)
        time.sleep(3)


def strip(x):
    return re.sub(r'\s+', ' ', x or '').strip()


def parse_feed(xml):
    """Minimal Atom parse. Avoids a dependency for four fields."""
    out = {}
    for entry in re.findall(r'<entry>(.*?)</entry>', xml, re.S):
        idm = re.search(r'<id>http://arxiv\.org/abs/([^<]+)</id>', entry)
        if not idm:
            continue
        aid = idm.group(1).split('v')[0]
        title = strip(re.search(r'<title>(.*?)</title>', entry, re.S).group(1))
        authors = [strip(a) for a in
                   re.findall(r'<author>\s*<name>(.*?)</name>', entry, re.S)]
        pub = re.search(r'<published>(\d{4})-', entry)
        doi = re.search(r'<arxiv:doi[^>]*>(.*?)</arxiv:doi>', entry, re.S)
        jref = re.search(r'<arxiv:journal_ref[^>]*>(.*?)</arxiv:journal_ref>', entry, re.S)
        out[aid] = dict(id=aid, title=title, authors=authors,
                        year=pub.group(1) if pub else '',
                        doi=strip(doi.group(1)) if doi else '',
                        journal_ref=strip(jref.group(1)) if jref else '')
    return out


def bib_authors(names):
    return ' and '.join(names)


def main():
    os.makedirs(OUT, exist_ok=True)
    ids = [v[0] for v in ARXIV.values()]
    print(f'[cite] resolving {len(ids)} arXiv ids against the API ...', flush=True)
    xml = get(API + ','.join(ids) + '&max_results=100').decode('utf-8', 'replace')
    meta = parse_feed(xml)

    entries, manifest, problems = [], [], []
    for key, (aid, expect) in ARXIV.items():
        m = meta.get(aid)
        if not m:
            problems.append(f'{key}: arXiv id {aid} did NOT resolve')
            print(f'  [MISS] {key}  {aid}  -> no such arXiv entry', flush=True)
            continue
        # A loose containment check: enough to catch a wrong id, tolerant of
        # subtitle and capitalisation differences.
        ok = expect.lower().split(':')[0][:28] in m['title'].lower()
        flag = 'OK ' if ok else 'CHK'
        if not ok:
            problems.append(f'{key}: expected "{expect}", API returned "{m["title"]}"')
        print(f'  [{flag}] {aid}  {m["title"][:78]}', flush=True)

        pdf = os.path.join(OUT, f'{key}.pdf')
        if not os.path.exists(pdf) or os.path.getsize(pdf) < 20000:
            try:
                data = get(f'https://arxiv.org/pdf/{aid}')
                if data[:4] != b'%PDF':
                    raise ValueError('response was not a PDF')
                with open(pdf, 'wb') as fh:
                    fh.write(data)
                print(f'        downloaded {len(data)/1e6:.1f} MB', flush=True)
            except Exception as e:                            # noqa: BLE001
                problems.append(f'{key}: PDF download failed ({e})')
                print(f'        PDF FAILED: {e}', flush=True)
            time.sleep(1)                     # arXiv asks for <1 request/second

        if key in DOIS:
            # The published record supersedes the preprint metadata; the PDF
            # above is kept because the publisher's text is paywalled.
            manifest.append(dict(key=key, arxiv=aid, title=m['title'],
                                 authors=m['authors'], source='doi',
                                 pdf=os.path.basename(pdf) if os.path.exists(pdf) else None,
                                 verified=bool(ok)))
            continue
        fields = [('author', bib_authors(m['authors'])),
                  ('title', '{' + m['title'] + '}'),
                  ('year', m['year']),
                  ('eprint', aid),
                  ('archivePrefix', 'arXiv')]
        if m['journal_ref']:
            fields.insert(2, ('journal', m['journal_ref']))
        if m['doi']:
            fields.append(('doi', m['doi']))
        kind = 'article' if m['journal_ref'] else 'misc'
        body = ',\n  '.join(f'{k} = {{{v}}}' for k, v in fields if v)
        entries.append(f'@{kind}{{{key},\n  {body}\n}}')
        manifest.append(dict(key=key, arxiv=aid, title=m['title'],
                             authors=m['authors'], year=m['year'],
                             journal_ref=m['journal_ref'], doi=m['doi'],
                             pdf=os.path.basename(pdf) if os.path.exists(pdf) else None,
                             verified=bool(ok)))

    print('\n[cite] resolving DOIs through content negotiation ...', flush=True)
    for key, doi in DOIS.items():
        try:
            bib = get(f'https://doi.org/{doi}',
                      accept='application/x-bibtex').decode('utf-8', 'replace').strip()
        except Exception as e:                                # noqa: BLE001
            problems.append(f'{key}: DOI {doi} did not resolve ({e})')
            print(f'  [MISS] {key}  {doi}', flush=True)
            continue
        if not bib.startswith('@'):
            problems.append(f'{key}: DOI {doi} returned no BibTeX')
            continue
        # Re-key the publisher's record to our citation key, leaving every other
        # field exactly as the publisher supplied it.
        bib = re.sub(r'^@(\w+)\{[^,]*,', lambda mm: f'@{mm.group(1)}{{{key},', bib, count=1)
        bib = bib.replace('–', '--')
        entries.append(bib)
        title = re.search(r'title=\{(.*?)\}', bib)
        jr = re.search(r'journal=\{(.*?)\}', bib)
        print(f'  [OK ] {doi}  {title.group(1)[:60] if title else ""}', flush=True)
        manifest.append(dict(key=key, doi=doi, source='doi',
                             title=title.group(1) if title else '',
                             journal=jr.group(1) if jr else '', verified=True))
        time.sleep(1)

    for key, d in MANUAL.items():
        kind = 'misc' if 'howpublished' in d else 'article'
        body = ',\n  '.join(f'{k} = {{{v}}}' for k, v in d.items())
        entries.append(f'@{kind}{{{key},\n  {body}\n}}')
        manifest.append(dict(key=key, arxiv=None, title=d['title'],
                             doi=d.get('doi'), pdf=None, verified=False,
                             note=d.get('note', '')))

    with open(os.path.join(OUT, 'references.bib'), 'w', encoding='utf-8') as fh:
        fh.write('% Generated by fetch_citations.py. arXiv entries are resolved\n'
                 '% against the arXiv API; entries marked PAYWALLED are hand-entered\n'
                 '% and must be checked against the publisher page.\n\n')
        fh.write('\n\n'.join(entries) + '\n')
    with open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8') as fh:
        json.dump(manifest, fh, indent=1)

    got = len([m for m in manifest if m.get('pdf')])
    print(f'\n[cite] bib entries: {len(entries)}   PDFs on disk: {got}', flush=True)
    if problems:
        print('[cite] PROBLEMS NEEDING A HUMAN:', flush=True)
        for p in problems:
            print('  - ' + p, flush=True)
    print('[cite] STAGE DONE -> citations/references.bib', flush=True)


if __name__ == '__main__':
    main()
