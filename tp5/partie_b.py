import math
from corpus import CORPUS

REQUETE="blockchain sécurité"


def stats(corpus):
    tokens={d:t.split() for d,t in corpus.items()}
    dl={d:len(t) for d,t in tokens.items()}
    avgdl=sum(dl.values())/len(dl)
    df={}
    for t in tokens.values():
        for m in set(t):
            df[m]=df.get(m,0)+1
    return tokens,dl,avgdl,df


def idf_bm25(df_t,N):
    return math.log(1+(N-df_t+0.5)/(df_t+0.5))


def idf_classique(df_t,N):
    return math.log10(N/df_t)


def score_tfidf(doc,tokens,df,N,requete=REQUETE):
    s=0.0
    for t in requete.split():
        tf=tokens[doc].count(t)
        if tf>0:
            s+=tf*idf_classique(df[t],N)
    return s


def score_bm25(doc,tokens,dl,avgdl,df,N,k1=1.2,b=0.75,requete=REQUETE):
    s=0.0
    K=k1*(1-b+b*dl[doc]/avgdl)
    for t in requete.split():
        tf=tokens[doc].count(t)
        if tf>0:
            s+=idf_bm25(df[t],N)*tf*(k1+1)/(tf+K)
    return s


def classement(corpus,modele,k1=1.2,b=0.75):
    tokens,dl,avgdl,df=stats(corpus)
    N=len(corpus)
    sc={}
    for d in corpus:
        if modele=="tfidf":
            sc[d]=score_tfidf(d,tokens,df,N)
        else:
            sc[d]=score_bm25(d,tokens,dl,avgdl,df,N,k1,b)
    return sorted(sc.items(),key=lambda x:(-x[1],x[0]))


def b2():
    print("===== B2 =====")
    tokens,dl,avgdl,df=stats(CORPUS)
    N=len(CORPUS)
    for d in CORPUS:
        print(f"|{d}| = {dl[d]}")
    print(f"avgdl = {avgdl}")
    for t in REQUETE.split():
        print(f"{t:<11} df={df[t]} IDF classique={idf_classique(df[t],N):.4f} IDF BM25={idf_bm25(df[t],N):.4f}")
    print()
    print(f"{'Doc':<5}{'tf blockchain':<15}{'tf sécurité':<13}{'TF-IDF':<10}{'BM25':<10}")
    for d in CORPUS:
        print(f"{d:<5}{tokens[d].count('blockchain'):<15}{tokens[d].count('sécurité'):<13}{score_tfidf(d,tokens,df,N):<10.4f}{score_bm25(d,tokens,dl,avgdl,df,N):<10.4f}")
    print()
    print("classement TF-IDF :",[(d,round(s,4)) for d,s in classement(CORPUS,"tfidf")])
    print("classement BM25   :",[(d,round(s,4)) for d,s in classement(CORPUS,"bm25")])
    print()


def b3(b=0.75):
    print(f"===== B3 (b={b}) =====")
    print(f"{'k1':<7}{'score D1':<11}{'score D2':<11}{'classement':<35}{'D1 devant D2 ?'}")
    for k1 in [0.01,0.5,1.2,2,5,10,50]:
        res=classement(CORPUS,"bm25",k1,b)
        sc=dict(res)
        ordre=" > ".join(d for d,_ in res)
        print(f"{k1:<7}{sc['D1']:<11.4f}{sc['D2']:<11.4f}{ordre:<35}{'oui' if sc['D1']>sc['D2'] else 'non'}")
    print()


def seuil_k1(b=0.75):
    bas,haut=0.01,1000.0
    for _ in range(60):
        m=(bas+haut)/2
        sc=dict(classement(CORPUS,"bm25",m,b))
        if sc["D1"]>sc["D2"]:
            haut=m
        else:
            bas=m
    return haut


def b4():
    print("===== B4 =====")
    print(f"{'n':<6}{'avgdl':<9}{'IDF':<8}{'score D1':<11}{'borne D1':<11}{'score D2':<10}")
    for n in [1,5,20,100,1000]:
        corpus=dict(CORPUS)
        corpus["D1"]="blockchain "*n
        tokens,dl,avgdl,df=stats(corpus)
        N=len(corpus)
        idf=idf_bm25(df["blockchain"],N)
        s1=score_bm25("D1",tokens,dl,avgdl,df,N)
        s2=score_bm25("D2",tokens,dl,avgdl,df,N)
        print(f"{n:<6}{avgdl:<9.2f}{idf:<8.4f}{s1:<11.4f}{idf*2.2:<11.4f}{s2:<10.4f}")
    print()


if __name__=="__main__":
    b2()
    b3()
    for b in [0,0.75,1]:
        print(f"seuil k1 pour que D1 passe devant D2 (b={b}) : k1 > {seuil_k1(b):.3f}")
    print()
    b4()
    for b in [0,1]:
        b3(b)
