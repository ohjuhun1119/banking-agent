"""80문항 네 방식의 판정을 방식별로 모은다: python eval/web_search/score80.py <판정 글>"""
import collections, json, re, sys
from pathlib import Path

NAME = {"맞": "맞음", "못": "못 찾음", "틀": "틀림", "안": "안 감"}
key = json.loads(Path("eval/web_search/runs/judge80/key.json").read_text())
rows = dict(re.findall(r"^\s*(\d{2})((?: [맞못틀안]){4})\s*$", Path(sys.argv[1]).read_text(), re.M))
assert len(rows) == 80, len(rows)
# 자료를 다시 보고 바꾼 판정: 질문 번호 → A~D
for fix in sys.argv[2:]:
    n, v = fix.split("=")
    rows[n] = " " + " ".join(v)
out = {n: dict(zip(key[str(int(n))], v.split())) for n, v in rows.items()}
for arm in ("none", "again", "pages", "both"):
    c = collections.Counter(NAME[v[arm]] for v in out.values())
    print(arm, dict(c))
for n, v in sorted(out.items()):
    if len(set(v.values())) > 1:
        print(n, v)
Path("eval/web_search/verdicts_jan80.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
