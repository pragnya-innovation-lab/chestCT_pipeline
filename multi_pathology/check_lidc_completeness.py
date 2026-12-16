"""Counts the DICOM objects of every LIDC CT series in the public IDC bucket and compares with the local download.
Writes E:/LIRDC/metadata/series_completeness.csv (series_uid, path, on_disk, expected, complete)."""
import csv
import glob
import os
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

META = r'E:\LIRDC\metadata'
BUCKET = 'https://idc-open-data.s3.amazonaws.com'


def count_objects(prefix):
    n, token = 0, None
    while True:
        q = {'list-type': '2', 'prefix': prefix}
        if token:
            q['continuation-token'] = token
        for attempt in range(5):
            try:
                xml = urllib.request.urlopen(f'{BUCKET}/?{urllib.parse.urlencode(q)}', timeout=60).read().decode()
                break
            except Exception:
                if attempt == 4:
                    raise
        n += len(re.findall(r'<Key>[^<]+\.dcm</Key>', xml))
        m = re.search(r'<NextContinuationToken>([^<]+)</NextContinuationToken>', xml)
        if not m:
            return n
        token = m.group(1)


def check(row):
    on_disk = len(glob.glob(os.path.join(row['S5cmdManifestPath'] or row['DownloadURL'], '*.dcm')))
    expected = count_objects(row['crdc_series_uuid'] + '/')
    return row['SeriesInstanceUID'], row['S5cmdManifestPath'], on_disk, expected


rows = [r for r in csv.DictReader(open(os.path.join(META, 'metadata.csv'))) if r['Modality'] == 'CT']
with ThreadPoolExecutor(32) as ex:
    results = list(ex.map(check, rows))
with open(os.path.join(META, 'series_completeness.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['series_uid', 'path', 'on_disk', 'expected', 'complete'])
    for uid, path, n, e in results:
        w.writerow([uid, path, n, e, int(n >= e > 0)])
print('CT series:', len(results), 'complete:', sum(n >= e > 0 for _, _, n, e in results))
