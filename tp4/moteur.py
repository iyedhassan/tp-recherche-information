from ir import *
from bm25 import *
from tp4 import charger_queries,charger_qrels,evaluer,classement

documents=charger_documents("documents.tsv")
queries=charger_queries("queries.tsv")
qrels=charger_qrels("qrels.tsv")
N=len(documents)
index_inverse=construire_index_enrichi(documents)
doc_len,avgdl=construire_stats(documents)
vocabulary=sorted(index_inverse)
vecteurs=construire_vecteurs(documents,vocabulary,index_inverse,N)

modele=2
k=5
k1=1.2
b=0.75
noms={1:"TF-IDF cosinus",2:"BM25",3:"Booleen AND"}
codes={1:"tfidf",2:"bm25",3:"bool"}

print("="*40)
print("     FIGL SEARCH ENGINE V3")
print("="*40)
print("Documents indexed :",N)
print("Vocabulary size   :",len(vocabulary))
print(f"avgdl             : {avgdl:.2f}")
print("Model : [1] TF-IDF cosinus [2] BM25 [3] Booleen AND")
print("Commandes : :model 2  :k 5  :params 1.2 0.75  :eval  :quit")
print("-"*40)


def court(texte,n=80):
    return texte if len(texte)<=n else texte[:n-3]+"..."


while True:
    try:
        ligne=input("Query > ").strip()
    except EOFError:
        break
    if ligne=="":
        continue
    if ligne.startswith(":"):
        p=ligne.split()
        cmd=p[0]
        if cmd==":quit":
            break
        elif cmd==":model" and len(p)==2 and p[1] in ("1","2","3"):
            modele=int(p[1])
            print("modele :",noms[modele])
        elif cmd==":k" and len(p)==2 and p[1] in ("3","5","10"):
            k=int(p[1])
            print("k =",k)
        elif cmd==":params" and len(p)==3:
            try:
                k1=float(p[1])
                b=float(p[2])
                print(f"k1 = {k1} | b = {b}")
            except ValueError:
                print("exemple : :params 1.2 0.75")
        elif cmd==":eval":
            pk,_,mp,nd=evaluer(codes[modele],list(queries),queries,qrels,documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs,k1,b)
            print(f"{noms[modele]} sur {len(queries)} requetes -> P@5 = {pk:.4f} | MAP = {mp:.4f} | nDCG@5 = {nd:.4f}")
        else:
            print("commande inconnue")
        print("-"*40)
        continue
    print()
    if modele==1:
        res=search(ligne,documents,index_inverse,vocabulary,N,k,vecteurs)
        for r,(d,s) in enumerate(res,1):
            print(f"{r}. {d} score = {s:.4f}")
            print("  ",court(documents[d]))
    elif modele==2:
        scores,detail=bm25_scores(ligne,index_inverse,doc_len,avgdl,N,k1,b)
        res=sorted(scores.items(),key=lambda x:(-x[1],num(x[0])))[:k]
        for r,(d,s) in enumerate(res,1):
            print(f"{r}. {d} score = {s:.4f}")
            print("  ",court(documents[d]))
            contrib=sorted(detail[d].items(),key=lambda x:-x[1])
            print("   ["+" | ".join(f"{t}: {v:.2f}" for t,v in contrib)+"]")
    else:
        res=recherche_booleenne(ligne,index_inverse)[:k]
        for r,d in enumerate(res,1):
            print(f"{r}. {d}")
            print("  ",court(documents[d]))
    if not res:
        print("aucun document trouve")
    print("-"*40)
