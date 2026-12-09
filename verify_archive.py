from pathlib import Path
import hashlib
p=Path(__file__).resolve().parent
rows=(p/'SHA256SUMS.txt').read_text().splitlines()
for line in rows:
    h,name=line.split('  ',1)
    assert hashlib.sha256((p/name).read_bytes()).hexdigest()==h,name
print(f'Archive integrity: {len(rows)} files verified.')
