"""임베딩 위에 얹은 작은 분류기가 할 일(do)을 얼마나 맞히는지 (SetFit 자체는 아니다). 대화 a로 배우고 b로 잰다. 실행: PYTHONPATH=. python eval/dialogs/classifier.py"""
import json,glob,numpy as np
from app.answer_cache import _vector
def L(s): return [(t["say"],t["do"]) for f in sorted(glob.glob(f".agent-chats/dialogs/{s}[0-9].txt")) for l in open(f) if l.startswith('{"turns"') for t in json.loads(l)["turns"]]
tr,te=L("a"),L("b"); V=lambda x:np.array([_vector(q) for q,_ in x]); A,B=V(tr),V(te)
A/=np.linalg.norm(A,axis=1,keepdims=True);B/=np.linalg.norm(B,axis=1,keepdims=True); S=B@A.T
knn=[max(set(z:=[tr[j][1] for j in np.argsort(-s)[:5]]),key=z.count) for s in S]
print("kNN",sum(p==y for p,(_,y) in zip(knn,te)),len(te))
labs=sorted({y for _,y in tr}); Y=np.array([[y==l for l in labs] for _,y in tr])*1.0
for lam in (.1,1):   # 임베딩 위에 얹은 작은 분류기(릿지)
    W=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@(Y*2-1)); P=B@W; ok=np.array([labs[i]==y for i,(_,y) in zip(P.argmax(1),te)])
    srt=np.sort(P,1); m=srt[:,-1]-srt[:,-2]; o=np.argsort(-m); print("분류기",lam,ok.sum(),len(te),"가장 확실한 절반의 정답",ok[o[:len(te)//2]].sum(),len(te)//2)
D=[t for d in json.load(open("eval/dialogs/runs/b_local.json")) for t in d["turns"]]; print("Qwen 읽기 (할 일+은행까지)",sum(t["ok"] for t in D),len(D))
