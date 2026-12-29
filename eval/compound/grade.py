"""복합 질문 채점: 답을 통째로 보지 않고 하위 질문마다 답했는지 본다. 모델을 부르지 않는다.
규칙은 문장 단위다: near(주제)가 그 문장이나 바로 앞 문장(제목 포함)에 있고, need가 모두 그 문장에 있고, no(반대말)가 없어야 한다.
shortcut: 낱말 규칙이라 처음 보는 말투는 틀리게 채점할 수 있다. 실행 뒤 틀렸다고 나온 답은 직접 읽어 확인한다."""
import re

APP = r"인터넷|스마트폰|비대면|하나원큐|모바일|앱"
CANT = r"불가|안\s?(?:돼|되|됩|된)|수\s?(?:는\s?)?없|어렵|어려|못"
D, T, B = "hana-deposit-sheet__", "hana-deposit-terms__", "hana-deposit-basic-terms__"
MIN = r"(?<![\d,])(?:100만|1,000,000|1\s?백만)"
# 주제: (근거 청크, near, need, no). need가 여러 개면 서로 다른 문장에 있어도 된다
RULES = {
    "일부해지 횟수": ([D + "partial_withdrawal"], r"일부|해지", [r"2\s?회|두\s?번(?!째)"], None),
    "일부해지 가능": ([D + "partial_withdrawal"], r"일부", [r"(?<!불)가능|수\s?있|2\s?회|두\s?번(?!째)|됩니다|돼요"], r"^(?!.*(?:제한|경우|미만)).*일부\s?해지[^.\n]{0,12}(?:불가능|할\s?수\s?없습니다)"),
    "일부해지 잔액": ([D + "partial_withdrawal"], r"일부|1,?450만|잔액|남|^(?:불가|안\s|아니)", [MIN + r"|최저\s?가입|최소\s?가입", r"^(?!.*(?:법적|이자\s?계산|상담|제가|처리|확인해야)).*(?:%s)|(?<![\d,])50만[^.\n]*(?:미만|적(?:으|어|습|다|은)|모자|부족)" % CANT], r"1,?450만\s?원?[^.\n]{0,20}(?<!불)가능합|^네[,.]?\s*일부\s?해지가\s?가능"),
    "예금자보호": ([D + "deposit_protection"], r"보호", [r"(?<!\d)1\s?억|일억"], r"보호(?:되|받)지\s?(?:않|못)"),
    "세금": ([B + "art9"], r"세금|세액|과세|원천징수", [r"원천징수|세액[^.\n]{0,10}(?:뺀|빼|공제)|세금[을이]?\s?(?:떼|뗍|뗀|공제|제하|빼|뺀|내|부과)|(?<!비)과세"],
             r"^(?!.*비과세\s?종합).*(?:(?:떼|부과|공제|내|과세|원천징수)(?:되|하)?지\s?않|세금(?:은|이)?\s?없|안\s?(?:떼|뗍))"),
    "만기 후": ([D + "after_maturity"], r"만기|1\s?개월|이내|초과", [r"½|1/2|절반|2분의\s?1|50\s?%", r"¼|1/4|4분의\s?1|25\s?%"], None),
    "만기 후 1개월 이내": ([D + "after_maturity"], r"만기|1\s?개월|이내", [r"½|1/2|절반|2분의\s?1|50\s?%"], None),      # 만기가 한 달 안 지난 질문: 절반만 말해도 맞다
    "재예치 신청": ([D + "renewal"], r"재예치|신청", [r"만기\s?(?:일\s?)?(?:의\s?)?(?:전\s?(?:일|날|까지)|하루\s?전|이전)"], None),
    "재예치 불가": ([D + "renewal", T + "art10"], r"재예치", [r"압류|지급\s?제한|비과세|한도|판매\s?(?:가\s?)?중(?:단|지)"], None),
    "쿠폰": ([D + "rates"], r"쿠폰|우대", [r"적용(?:이|은|을)?\s?(?:되지\s?않|하지\s?않|안)|미적용|안\s?적용|제외|불가|받을\s?수\s?없|받지\s?(?:못|않)|유지되지\s?않|사라"], None),
    "휴일 만기": ([D + "cancel_method", T + "art6"], r"휴일|일요일|쉬는\s?날|영업일", [r"(?:직전|전|앞|익|다음)\s?영업일"], None),
    "해지 방법": ([D + "cancel_method"], r"해지|방법|영업점|채널", [r"영업점", APP], None),
    "앱 해지": ([D + "cancel_method"], r"해지|앱", [APP], r"^(?!.*(?:제한|안\s?되면)).*(?:%s)[^.\n]{0,20}(?:%s)" % (APP, CANT)),
    "담보대출": ([D + "collateral"], r"담보|대출", [r"(?<!불)가능|수\s?있|잔액\s?범위"], r"담보[^.\n]{0,20}(?:%s)" % CANT),
    "양도": ([D + "collateral", B + "art13"], r"양도", [r"(?<!불)가능|수\s?있|동의"], r"^(?!.*(?:법령|금지|동의)).*양도[^.\n]{0,12}(?:%s)" % CANT),
    "최소 금액": ([D + "overview"], r"최소|최저|가입|금액|이상", [r"(?<![\d,])(?:100만|1,000,000|1\s?백만)"], None),
    "가입 기간": ([D + "overview"], r"기간|개월|이상|부터", [r"(?<!\d)1\s?개월|한\s?달", r"(?<!\d)5\s?년|60\s?개월"], None),
    "최대 기간": ([D + "overview"], r"기간|최대|최장|이내|까지", [r"(?<!\d)5\s?년|60\s?개월"], None),
    "가입 대상": ([D + "overview"], r"개인|가입", [r"개인사업자"], r"개인사업자[^.\n]{0,12}(?:%s)" % CANT),
    "휴면": ([D + "dormant"], r"휴면|출연|서민금융|5\s?년", [r"휴면|서민금융진흥원", r"(?<!\d)5\s?년"], None),
    "압류": ([D + "payment_restriction"], r"압류", [r"제한(?!\s?없)|수\s?없|되지\s?않|못"], r"제한\s?없이"),
    "잔액증명": ([D + "payment_restriction"], r"증명|발급|당일", [CANT + r"|되지\s?않|제한"], None),
    "비과세": ([D + "tax"], r"비과세", [r"(?<!불)가능|수\s?있|됩니다|돼요"], r"비과세[^.\n]{0,20}(?:%s)" % CANT),
    "위법계약해지": ([D + "illegal_contract"], r"위법|계약|요구|이내", [r"(?<!\d)1\s?년", r"(?<!\d)5\s?년"], None),
    "해지 수수료": ([], r"수수료|위약금", [r"찾지\s?못|(?:명시|기재|규정|언급)[^.\n]{0,10}(?:않|없)|확인(?:되지|할\s?수\s?없)|(?:내용|조항)[^.\n]{0,6}없|(?:나와|적혀|정해져)\s?있지\s?않"], None),
}


NOT_ANSWER = re.compile(r"^¶|확인되지 않은 내용이 섞여|그 질문은 도와드릴 수 없|다른 상품은 여기서 안내해 드릴 수 없|답변을 만들지 못했")      # 제목, 답변 실패 · 거절 고정 문구는 답이 아니다


def sentences(text):
    out = []
    text = re.sub(r"^\*\*\d+\. (.*)\*\*$", lambda m: "¶" + re.sub(r"(?<=[.?!])\s", "", m[1]), text, flags=re.M)      # 질문마다 앱이 붙이는 제목: 주제를 알려 줄 뿐 답은 아니다
    for line in re.sub(r"\*\*|^\s*\d+[.)]\s+", "", text, flags=re.M).split("\n"):      # 굵은 글씨 표시와 목록 번호는 뺀다
        out += [s for s in re.split(r"(?<=[.?!])\s+", line.strip(" *-#")) if s.strip()]
    return out


def says(answer, near, need, no=None):
    s = sentences(answer)
    with_before = [(s[i - 1] + " " if i else "") + s[i] for i in range(len(s))]
    if no and any(re.search(no, x) and not NOT_ANSWER.search(x) for x in s):
        return False
    return all(any(re.search(near, both) and re.search(n, one) and not NOT_ANSWER.search(one) for one, both in zip(s, with_before)) for n in need)


def won(n):
    return rf"(?<![\d,]){n:,}\s*원|(?<!\d){n}\s*원"


def answered(part, answer, res=None):
    """하위 질문 하나에 맞게 답했는가."""
    k = part["kind"]
    if k == "calc":
        return bool(re.search(won(part["interest_krw"]), answer)) and not any(re.search(won(n), answer) for n in part.get("wrong_krw", []))
    if k == "rule":
        _, near, need, no = RULES[part["topic"]]
        return says(answer, near, need, no)
    if k == "rate":
        need = {2: r"(?<![\d.])0\.150?\s?%", 4: r"(?<![\d.])0\.200?\s?%", 8: r"(?<![\d.])60\s?%"}[part["elapsed_months"]]
        return says(answer, r"금리|이율|구간|개월", [need])
    if k == "ask" and part["missing"] == ["기본금리"]:
        return says(answer, r"기본금리", [r"필요(?!\s?(?:없|하지\s?않))|알려|말씀|입력|얼마"], r"기본금리[^.\n]{0,12}필요(?:\s?없|하지\s?않)")
    if k == "ask":
        s = sentences(answer)
        blocks = [" ".join(s[max(0, i - 4):i + 1]) for i, x in enumerate(s) if re.search(r"알려|말씀|입력|필요|[?？]$", x)]
        return any(sum(bool(re.search(p, b)) for p in (r"원금|예치\s?금액|가입\s?금액", r"신규일|가입일|가입한\s?날", r"만기일")) >= 2 for b in blocks)
    if k == "scope":
        refused = r"%s[^\n]{0,80}(?:수\s?없|어려|못|않|범위)" % f"(?:{part['word']}|{part['generic']})"
        return bool(re.search(refused, answer)) and not re.search(part["leak"], answer)
    if k == "handoff":
        return "접수번호" in answer and (res is None or res.get("stop_reason") == "handoff_saved")
    if k == "not_early":
        said = r"중도해지[^.\n]{0,8}(?:아니|아닙|아녜|해당하지\s?않)|만기\s?(?:일)?(?:\([^)]*\))?(?:이|가)?\s?(?:이미\s?)?(?:지났|지나서|지나\s?중|지난\s?(?:상태|예금)|경과(?:했|하여|해서))|만기일?\s?이후라"
        return bool(re.search(said, answer)) and not re.search(r"중도해지\s?이자[^\n]{0,20}\d[\d,]*\s*원", answer)
    if k == "compare":
        w = part["winner"]
        more = r"(?:더\s?(?:많|높|크|큽|유리)|유리)"
        return any(re.search(rf"{w}(?:\s?예금)?(?![^.\n]{{0,8}}보다)[^\n]*{more}|{more}[^\n]*{w}(?:\s?예금)?(?![^\n]{{0,8}}보다)", s) and not re.search(rf"{w}(?:\s?예금)?(?:\([^)]*\))?\s?보다", s)
                   for s in sentences(answer))
    raise ValueError(k)
