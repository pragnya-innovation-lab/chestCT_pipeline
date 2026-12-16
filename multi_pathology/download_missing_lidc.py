"""Downloads the LIDC CT series that were never downloaded (series_to_redownload.csv rows without a local path) from
the public IDC bucket into E:/LIRDC/lidc_idri/<PatientID>/<StudyInstanceUID>/<SeriesInstanceUID>/ and appends their
IDC instance counts to series_completeness.csv."""
import csv
import os

from idc_index import IDCClient

META = r'E:\LIRDC\metadata'
ROOT = r'E:\LIRDC\lidc_idri'

uids = [r['series_uid'] for r in csv.DictReader(open(os.path.join(META, 'series_to_redownload.csv'))) if not r['path']]
c = IDCClient()
c.download_from_selection(seriesInstanceUID=uids, downloadDir=ROOT, dirTemplate='%PatientID/%StudyInstanceUID/%SeriesInstanceUID',
                          show_progress_bar=False, quiet=False)
df = c.index[c.index.SeriesInstanceUID.isin(uids)]
path = os.path.join(META, 'series_completeness.csv')
rows = [r for r in csv.DictReader(open(path)) if r['series_uid'] not in set(uids)]
for _, s in df.iterrows():
    folder = os.path.join(ROOT, s.PatientID, s.StudyInstanceUID, s.SeriesInstanceUID)
    n = len([f for f in os.listdir(folder) if f.endswith('.dcm')]) if os.path.isdir(folder) else 0
    rows.append({'series_uid': s.SeriesInstanceUID, 'path': folder, 'on_disk': n, 'expected': int(s.instanceCount),
                 'complete': int(n >= s.instanceCount)})
with open(path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['series_uid', 'path', 'on_disk', 'expected', 'complete'])
    w.writeheader()
    w.writerows(rows)
print('downloaded series complete:', sum(int(r['complete']) for r in rows if r['series_uid'] in set(uids)), '/', len(uids))
