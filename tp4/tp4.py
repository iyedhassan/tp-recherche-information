import os
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from ir import *
from bm25 import *

os.makedirs("figures",exist_ok=True)


def charger_queries(chemin):
    queries={}
    with open(chemin,encoding="utf-8") as f:
        for ligne in f:
            ligne=ligne.strip()
            if ligne:
                qid,texte=ligne.split("\t",1)
                queries[qid]=texte
    return queries


def charger_qrels(chemin):
    qrels={}
    with open(chemin,encoding="utf-8") as f:
        next(f)
        for ligne in f:
            ligne=ligne.strip()
            if ligne:
                qid,doc,g=ligne.split("\t")
                qrels.setdefault(qid,{})[doc]=int(g)
    return qrels


def titre(t):
    print()
    print("="*12,t,"="*12)


def exercice1(documents,doc_len,avgdl):
    titre("Exercice 1")
    tries=sorted(doc_len.items(),key=lambda x:(x[1],num(x[0])))
    print("5 plus courts :",tries[:5])
    print("5 plus longs  :",tries[-5:][::-1])
    print("N =",len(documents),"| avgdl =",round(avgdl,4))


def exercice2(index_inverse,N):
    titre("Exercice 2")
    print(f"{'terme':<14}{'DF':<5}{'IDF tfidf':<11}{'IDF bm25':<10}{'IDF RSJ':<10}")
    termes=["retrieval","documents","search","information","embeddings","boolean","blockchain","bm25"]
    for t in termes:
        print(f"{t:<14}{index_inverse[t]['df']:<5}{calculer_idf(t,index_inverse,N):<11.4f}{idf_bm25(t,index_inverse,N):<10.4f}{idf_rsj(t,index_inverse,N):<10.4f}")
    print()
    print("RSJ negatif quand df > N/2 =",N/2)
    for df in [1,5,10,15,16,20,25,30]:
        v=math.log((N-df+0.5)/(df+0.5))
        print(f"  df={df:<3} RSJ={v:+.4f}")


def afficher_tableau(query,res,documents):
    print("Query >",query)
    print(f"{'Rank':<5} {'DocID':<6} {'Score':<8} Document")
    print("-"*75)
    for r,(d,s) in enumerate(res,1):
        texte=documents[d] if len(documents[d])<70 else documents[d][:67]+"..."
        print(f"{r:<5} {d:<6} {s:<8.4f} {texte}")
    print()


def exercice3(documents,index_inverse,doc_len,avgdl,N,queries):
    titre("Exercice 3")
    for qid in ["Q1","Q2","Q3","Q4","Q5"]:
        q=queries[qid]
        res=bm25_search(q,index_inverse,doc_len,avgdl,N)
        afficher_tableau(q,res,documents)
    print("requete avec terme repete : 'dense dense retrieval'")
    a=bm25_search("dense retrieval",index_inverse,doc_len,avgdl,N,k=3)
    b=bm25_search("dense dense retrieval",index_inverse,doc_len,avgdl,N,k=3)
    print("  'dense retrieval'       :",[(d,round(s,4)) for d,s in a])
    print("  'dense dense retrieval' :",[(d,round(s,4)) for d,s in b],"(chaque terme compte une fois)")
    print()
    print(f"{'requete':<32}{'docs visites BM25':<20}{'docs visites cosinus':<20}")
    for qid in ["Q1","Q2","Q3","Q4","Q5"]:
        q=queries[qid]
        visites=set()
        for t in set(preprocess(q)):
            if t in index_inverse:
                visites|=set(index_inverse[t]["postings"])
        print(f"{q:<32}{len(visites):<20}{N:<20}")


def exercice4():
    titre("Exercice 4")
    mini={"D1":"information retrieval systems","D2":"information retrieval models vector",
          "D3":"boolean retrieval model","D4":"vector space model information"}
    idx=construire_index_enrichi(mini,stopwords=False)
    dl,avg=construire_stats(mini,stopwords=False)
    N=len(mini)
    q="information retrieval model"
    res=bm25_search(q,idx,dl,avg,N,1.2,0.75,None,stopwords=False)
    attendu={"D3":1.1150,"D4":0.9919,"D1":0.7576,"D2":0.6740}
    print("N =",N,"| avgdl =",avg)
    for r,(d,s) in enumerate(res,1):
        print(f"  {r}. {d} {s:.4f} (attendu {attendu[d]:.4f})")
        assert abs(s-attendu[d])<1e-3
    assert [d for d,_ in res]==["D3","D4","D1","D2"]
    print("test OK")
    print()
    print("detail D3 :")
    K=facteur_K(dl["D3"],avg,1.2,0.75)
    print(f"  |D3| = {dl['D3']} avgdl = {avg} K = {K:.4f}")
    _,detail=bm25_scores(q,idx,dl,avg,N,stopwords=False)
    for t in preprocess(q,False):
        if t in idx and "D3" in idx[t]["postings"]:
            print(f"  {t:<12} IDF = {idf_bm25(t,idx,N):.4f} contribution = {detail['D3'][t]:.4f}")
        else:
            print(f"  {t:<12} absent de D3")
    try:
        from rank_bm25 import BM25Okapi
        corpus=[mini[d].split() for d in mini]
        bm=BM25Okapi(corpus,k1=1.2,b=0.75)
        sc=bm.get_scores(q.split())
        print()
        print("rank_bm25 (BM25Okapi) :")
        for d,s in zip(mini,sc):
            print(f"  {d} {s:.4f}")
        print("  idf utilise par rank_bm25 :",{t:round(v,4) for t,v in bm.idf.items()})
    except ImportError:
        print("rank_bm25 non installe (pip install rank_bm25)")


def exercice5(index_inverse,doc_len,avgdl,N):
    titre("Exercice 5")
    docs=["D26","D27","D28"]
    idf=idf_bm25("blockchain",index_inverse,N)
    print("longueurs :",{d:doc_len[d] for d in docs},"| IDF(blockchain) =",round(idf,4))
    print(f"{'k1':<6}"+"".join(f"{d+' tfsat':<12}{d+' score':<12}" for d in docs))
    for k1 in [0,0.5,1.2,2,10]:
        ligne=f"{k1:<6}"
        for d in docs:
            tf=index_inverse["blockchain"]["postings"][d]["tf"]
            K=facteur_K(doc_len[d],avgdl,k1,0.75)
            s=tf_sat(tf,K,k1)
            ligne+=f"{s:<12.4f}{s*idf:<12.4f}"
        print(ligne)
    plt.figure(figsize=(8,5))
    tfs=list(range(0,31))
    for k1 in [0,0.5,1.2,2,10]:
        K=k1
        ys=[tf_sat(tf,K,k1) if k1>0 else (1 if tf>0 else 0) for tf in tfs]
        ligne,=plt.plot(tfs,ys,label=f"k1={k1}")
        plt.axhline(k1+1,linestyle="--",color=ligne.get_color(),linewidth=0.8)
    plt.plot(tfs,[1+math.log10(t) if t>0 else 0 for t in tfs],color="black",label="TF TP3 (1+log10 tf)")
    plt.plot(tfs,tfs,color="gray",linestyle=":",label="TF brut")
    plt.ylim(0,12)
    plt.xlabel("tf")
    plt.ylabel("composante TF")
    plt.title("Saturation du TF dans BM25 (|D|=avgdl)")
    plt.legend()
    plt.savefig("figures/ex5_saturation.png",dpi=120)
    plt.close()
    print("figure : figures/ex5_saturation.png")


def exercice6(index_inverse,doc_len,avgdl,N):
    titre("Exercice 6")
    court,long="D29","D30"
    idf=idf_bm25("blockchain",index_inverse,N)
    print(f"|court| = {doc_len[court]} |long| = {doc_len[long]} avgdl = {avgdl:.2f}")
    bs=[0,0.25,0.5,0.75,1]
    ratios=[]
    print(f"{'b':<6}{'K court':<10}{'TF court':<10}{'score c':<10}{'K long':<10}{'TF long':<10}{'score l':<10}{'ratio':<8}")
    for b in bs:
        kc=facteur_K(doc_len[court],avgdl,1.2,b)
        kl=facteur_K(doc_len[long],avgdl,1.2,b)
        tc=tf_sat(3,kc,1.2)
        tl=tf_sat(3,kl,1.2)
        ratios.append(tc/tl)
        print(f"{b:<6}{kc:<10.4f}{tc:<10.4f}{tc*idf:<10.4f}{kl:<10.4f}{tl:<10.4f}{tl*idf:<10.4f}{tc/tl:<8.4f}")
    plt.figure(figsize=(6,4))
    plt.plot(bs,ratios,marker="o")
    plt.xlabel("b")
    plt.ylabel("score(court) / score(long)")
    plt.title("Effet de b sur deux documents (tf=3)")
    plt.grid(alpha=0.3)
    plt.savefig("figures/ex6_ratio_b.png",dpi=120)
    plt.close()
    print("figure : figures/ex6_ratio_b.png")


def exercice7(documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs,queries):
    titre("Exercice 7")
    pire=None
    for qid in ["Q1","Q2","Q3","Q4","Q5"]:
        q=queries[qid]
        cos=search(q,documents,index_inverse,vocabulary,N,None,vecteurs)
        bm=bm25_search(q,index_inverse,doc_len,avgdl,N,k=None)
        print("Query >",q)
        print(f"{'Rank':<5}| {'TF-IDF cosinus':<20}| BM25 (k1=1.2, b=0.75)")
        print("-----+---------------------+----------------------")
        for r in range(5):
            a=f"{cos[r][0]} {cos[r][1]:.4f}" if r<len(cos) else ""
            c=f"{bm[r][0]} {bm[r][1]:.4f}" if r<len(bm) else ""
            print(f"{r+1:<5}| {a:<20}| {c}")
        communs=set(d for d,_ in cos[:5])&set(d for d,_ in bm[:5])
        sc_cos=dict(cos)
        sc_bm=dict(bm)
        ids=list(documents)
        rho,_=spearmanr([sc_cos.get(d,0) for d in ids],[sc_bm.get(d,0) for d in ids])
        rang_cos={d:i for i,(d,_) in enumerate(cos,1)}
        rang_bm={d:i for i,(d,_) in enumerate(bm,1)}
        for d in rang_cos:
            ecart=abs(rang_cos[d]-rang_bm[d])
            if pire is None or ecart>pire[0]:
                pire=(ecart,d,q,rang_cos[d],rang_bm[d])
        print(f"communs Top-5 : {len(communs)} {sorted(communs,key=num)} | Spearman = {rho:.4f}")
        print()
    ecart,d,q,rc,rb=pire
    print(f"plus grand changement : {d} pour '{q}' rang cosinus {rc} -> rang BM25 {rb}")
    print(f"  |{d}| = {doc_len[d]} (avgdl = {avgdl:.2f})")
    for t in set(preprocess(q)):
        if t in index_inverse and d in index_inverse[t]["postings"]:
            print(f"  tf({t}) = {index_inverse[t]['postings'][d]['tf']}")


def classement(modele,q,documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs,k1=1.2,b=0.75):
    if modele=="bool":
        return recherche_booleenne(q,index_inverse)
    if modele=="tfidf":
        return [d for d,_ in search(q,documents,index_inverse,vocabulary,N,None,vecteurs)]
    return [d for d,_ in bm25_search(q,index_inverse,doc_len,avgdl,N,k1,b,None)]


def evaluer(modele,qids,queries,qrels,documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs,k1=1.2,b=0.75):
    p=r=ap=nd=0.0
    for qid in qids:
        rk=classement(modele,queries[qid],documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs,k1,b)
        p+=precision_at_k(rk,qrels[qid],5)
        r+=recall_at_k(rk,qrels[qid],5)
        ap+=average_precision(rk,qrels[qid])
        nd+=ndcg_at_k(rk,qrels[qid],5)
    n=len(qids)
    return p/n,r/n,ap/n,nd/n


def exercice9(queries,qrels,documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs):
    titre("Exercice 9")
    qr={"A":2,"B":2,"C":1,"E":1}
    rk=["A","X","C","B","Y"]
    p=precision_at_k(rk,qr,5)
    r=recall_at_k(rk,qr,5)
    ap=average_precision(rk,qr)
    nd=ndcg_at_k(rk,qr,5)
    print(f"test unitaire : P@5={p:.4f} R@5={r:.4f} AP={ap:.4f} nDCG@5={nd:.4f}")
    assert abs(p-0.6)<1e-4
    assert abs(r-0.75)<1e-4
    assert abs(ap-0.6042)<1e-4
    assert abs(nd-0.8017)<1e-4
    print("test OK")
    print()
    qids=list(queries)
    print(f"{'Modele':<20}{'P@5':<8}{'R@5':<8}{'MAP':<8}{'nDCG@5':<8}")
    for nom,m in [("Booleen AND","bool"),("TF-IDF + cosinus","tfidf"),("BM25 (1.2 ; 0.75)","bm25")]:
        p,r,ap,nd=evaluer(m,qids,queries,qrels,documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs)
        print(f"{nom:<20}{p:<8.4f}{r:<8.4f}{ap:<8.4f}{nd:<8.4f}")
    print()
    print("AP par requete :")
    print(f"{'':<5}{'bool':<8}{'tfidf':<8}{'bm25':<8}")
    for qid in qids:
        ligne=f"{qid:<5}"
        for m in ["bool","tfidf","bm25"]:
            rk=classement(m,queries[qid],documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs)
            ligne+=f"{average_precision(rk,qrels[qid]):<8.4f}"
        print(ligne,queries[qid])


def exercice10(queries,qrels,documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs):
    titre("Exercice 10")
    k1s=[0.5,0.8,1.2,1.6,2.0]
    bs=[0,0.25,0.5,0.75,1]
    qids=list(queries)
    grille=[]
    print("MAP toutes requetes (lignes k1, colonnes b)")
    print(f"{'k1/b':<6}"+"".join(f"{b:<8}" for b in bs))
    for k1 in k1s:
        ligne=[]
        for b in bs:
            ligne.append(evaluer("bm25",qids,queries,qrels,documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs,k1,b)[2])
        grille.append(ligne)
        print(f"{k1:<6}"+"".join(f"{v:<8.4f}" for v in ligne))
    plt.figure(figsize=(6,5))
    plt.imshow(grille,cmap="viridis",origin="lower")
    plt.colorbar(label="MAP")
    plt.xticks(range(len(bs)),bs)
    plt.yticks(range(len(k1s)),k1s)
    plt.xlabel("b")
    plt.ylabel("k1")
    for i in range(len(k1s)):
        for j in range(len(bs)):
            plt.text(j,i,f"{grille[i][j]:.3f}",ha="center",va="center",color="white",fontsize=8)
    plt.title("MAP de BM25 selon (k1, b)")
    plt.savefig("figures/ex10_heatmap.png",dpi=120)
    plt.close()
    print("figure : figures/ex10_heatmap.png")
    app=["Q1","Q2","Q3","Q4","Q5"]
    test=["Q6","Q7","Q8"]
    meilleur=None
    for k1 in k1s:
        for b in bs:
            m=evaluer("bm25",app,queries,qrels,documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs,k1,b)[2]
            if meilleur is None or m>meilleur[0]+1e-12:
                meilleur=(m,k1,b)
    _,k1b,bb=meilleur
    print()
    print(f"{'Configuration':<28}{'MAP app':<10}{'MAP test':<10}")
    for nom,k1,b in [("Defaut (1.2 ; 0.75)",1.2,0.75),(f"Meilleur ({k1b} ; {bb})",k1b,bb)]:
        ma=evaluer("bm25",app,queries,qrels,documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs,k1,b)[2]
        mt=evaluer("bm25",test,queries,qrels,documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs,k1,b)[2]
        print(f"{nom:<28}{ma:<10.4f}{mt:<10.4f}")
    meilleur_test=max(((evaluer("bm25",test,queries,qrels,documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs,k1,b)[2],k1,b) for k1 in k1s for b in bs))
    print(f"meilleur couple sur le test seul : k1={meilleur_test[1]} b={meilleur_test[2]} MAP={meilleur_test[0]:.4f}")


def expansion(q,index_inverse,doc_len,avgdl,N,m=3,e=5):
    top=bm25_search(q,index_inverse,doc_len,avgdl,N,k=m)
    termes_q=set(preprocess(q))
    s={}
    for d,_ in top:
        for t in index_inverse:
            if t in termes_q:
                continue
            if d in index_inverse[t]["postings"]:
                s[t]=s.get(t,0)+poids_tfidf(t,d,index_inverse,N)
    return [t for t,_ in sorted(s.items(),key=lambda x:(-x[1],x[0]))[:e]]


def bm25_prf(q,index_inverse,doc_len,avgdl,N,alpha=0.5):
    ajout=expansion(q,index_inverse,doc_len,avgdl,N)
    scores,_=bm25_scores(q,index_inverse,doc_len,avgdl,N)
    sup,_=bm25_scores(" ".join(ajout),index_inverse,doc_len,avgdl,N)
    for d,v in sup.items():
        scores[d]=scores.get(d,0)+alpha*v
    res=sorted(scores.items(),key=lambda x:(-x[1],num(x[0])))
    return [d for d,_ in res],ajout


def exercice11(queries,qrels,index_inverse,doc_len,avgdl,N):
    titre("Exercice 11 (bonus)")
    total_sans=0
    total_avec=0
    print(f"{'Q':<4}{'AP sans':<9}{'AP avec':<9}termes ajoutes")
    for qid,q in queries.items():
        sans=[d for d,_ in bm25_search(q,index_inverse,doc_len,avgdl,N,k=None)]
        avec,ajout=bm25_prf(q,index_inverse,doc_len,avgdl,N)
        a1=average_precision(sans,qrels[qid])
        a2=average_precision(avec,qrels[qid])
        total_sans+=a1
        total_avec+=a2
        print(f"{qid:<4}{a1:<9.4f}{a2:<9.4f}{ajout}")
    n=len(queries)
    print(f"MAP sans expansion = {total_sans/n:.4f} | avec expansion = {total_avec/n:.4f}")


if __name__=="__main__":
    documents=charger_documents("documents.tsv")
    queries=charger_queries("queries.tsv")
    qrels=charger_qrels("qrels.tsv")
    N=len(documents)
    index_inverse=construire_index_enrichi(documents)
    doc_len,avgdl=construire_stats(documents)
    vocabulary=sorted(index_inverse)
    vecteurs=construire_vecteurs(documents,vocabulary,index_inverse,N)
    exercice1(documents,doc_len,avgdl)
    exercice2(index_inverse,N)
    exercice3(documents,index_inverse,doc_len,avgdl,N,queries)
    exercice4()
    exercice5(index_inverse,doc_len,avgdl,N)
    exercice6(index_inverse,doc_len,avgdl,N)
    exercice7(documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs,queries)
    exercice9(queries,qrels,documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs)
    exercice10(queries,qrels,documents,index_inverse,doc_len,avgdl,N,vocabulary,vecteurs)
    exercice11(queries,qrels,index_inverse,doc_len,avgdl,N)
