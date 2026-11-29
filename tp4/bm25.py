import math
from ir import preprocess,num


def construire_stats(documents,stopwords=True):
    doc_len={}
    for doc_id,texte in documents.items():
        doc_len[doc_id]=len(preprocess(texte,stopwords))
    avgdl=sum(doc_len.values())/len(doc_len)
    return doc_len,avgdl


def idf_bm25(terme,index_inverse,N):
    df=index_inverse[terme]["df"]
    return math.log(1+(N-df+0.5)/(df+0.5))


def idf_rsj(terme,index_inverse,N):
    df=index_inverse[terme]["df"]
    return math.log((N-df+0.5)/(df+0.5))


def facteur_K(dl,avgdl,k1,b):
    return k1*(1-b+b*dl/avgdl)


def tf_sat(tf,K,k1):
    if tf==0:
        return 0.0
    return tf*(k1+1)/(tf+K)


def bm25_scores(query,index_inverse,doc_len,avgdl,N,k1=1.2,b=0.75,stopwords=True):
    scores={}
    detail={}
    termes=list(dict.fromkeys(preprocess(query,stopwords)))
    for t in termes:
        if t not in index_inverse:
            continue
        idf=idf_bm25(t,index_inverse,N)
        for doc_id,info in index_inverse[t]["postings"].items():
            tf=info["tf"]
            K=facteur_K(doc_len[doc_id],avgdl,k1,b)
            c=idf*tf*(k1+1)/(tf+K)
            scores[doc_id]=scores.get(doc_id,0)+c
            detail.setdefault(doc_id,{})[t]=c
    return scores,detail


def bm25_search(query,index_inverse,doc_len,avgdl,N,k1=1.2,b=0.75,k=5,stopwords=True):
    scores,_=bm25_scores(query,index_inverse,doc_len,avgdl,N,k1,b,stopwords)
    results=sorted(scores.items(),key=lambda x:(-x[1],num(x[0])))
    return results if k is None else results[:k]


def precision_at_k(ranking,qrels_q,k):
    top=ranking[:k]
    pert=sum(1 for d in top if qrels_q.get(d,0)>=1)
    return pert/k


def recall_at_k(ranking,qrels_q,k):
    total=sum(1 for g in qrels_q.values() if g>=1)
    if total==0:
        return 0.0
    pert=sum(1 for d in ranking[:k] if qrels_q.get(d,0)>=1)
    return pert/total


def average_precision(ranking,qrels_q):
    total=sum(1 for g in qrels_q.values() if g>=1)
    if total==0:
        return 0.0
    trouves=0
    somme=0.0
    for i,d in enumerate(ranking,1):
        if qrels_q.get(d,0)>=1:
            trouves+=1
            somme+=trouves/i
    return somme/total


def dcg(grades):
    return sum(g/math.log2(i+1) for i,g in enumerate(grades,1))


def ndcg_at_k(ranking,qrels_q,k):
    grades=[qrels_q.get(d,0) for d in ranking[:k]]
    ideal=sorted(qrels_q.values(),reverse=True)[:k]
    idcg=dcg(ideal)
    if idcg==0:
        return 0.0
    return dcg(grades)/idcg
