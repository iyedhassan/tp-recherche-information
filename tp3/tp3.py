import re
import math

STOPWORDS={"a","an","the","and","or","not","of","to","in","on","for","as","is","are","be","by",
           "it","its","their","that","this","with","without","over","each","how","many","such",
           "any","while","before","during","into","from","at","which","what"}


def charger_documents(chemin):
    documents={}
    with open(chemin,encoding="utf-8") as f:
        for ligne in f:
            ligne=ligne.strip()
            if ligne=="":
                continue
            doc_id,texte=ligne.split("\t",1)
            documents[doc_id]=texte
    return documents


def stem(mot):
    if len(mot)>4 and mot.endswith("ies"):
        return mot[:-3]+"y"
    if len(mot)>4 and mot.endswith(("xes","ches","shes","sses")):
        return mot[:-2]
    if len(mot)>3 and mot.endswith("s") and not mot.endswith(("ss","us")):
        return mot[:-1]
    if len(mot)>5 and mot.endswith("ing"):
        return mot[:-3]
    if len(mot)>4 and mot.endswith("ed"):
        return mot[:-2]
    return mot


def tokeniser(text):
    return re.findall(r"\b\w+\b",text.lower())


def preprocess(text,stemming=False):
    tokens=tokeniser(text)
    tokens=[t for t in tokens if t not in STOPWORDS]
    if stemming:
        tokens=[stem(t) for t in tokens]
    return tokens


def construire_index_enrichi(documents,stemming=False):
    index_inverse={}
    for doc_id,texte in documents.items():
        for t in preprocess(texte,stemming):
            if t not in index_inverse:
                index_inverse[t]={"df":0,"postings":{}}
            postings=index_inverse[t]["postings"]
            if doc_id not in postings:
                postings[doc_id]={"tf":0}
                index_inverse[t]["df"]+=1
            postings[doc_id]["tf"]+=1
    return index_inverse


def calculer_idf(terme,index_inverse,N):
    if terme not in index_inverse:
        return 0.0
    df=index_inverse[terme]["df"]
    idf=math.log10(N/df)
    return idf


def poids_tf(tf):
    if tf<=0:
        return 0.0
    return 1+math.log10(tf)


def poids_tfidf(terme,doc_id,index_inverse,N):
    if terme not in index_inverse:
        return 0.0
    info=index_inverse[terme]["postings"].get(doc_id)
    if info is None:
        return 0.0
    poids=poids_tf(info["tf"])*calculer_idf(terme,index_inverse,N)
    return poids


def document_vector(doc_id,vocabulary,index_inverse,N):
    vector=[]
    for t in vocabulary:
        vector.append(poids_tfidf(t,doc_id,index_inverse,N))
    return vector


def query_vector(query,vocabulary,index_inverse,N,stemming=False):
    tf_q={}
    for t in preprocess(query,stemming):
        tf_q[t]=tf_q.get(t,0)+1
    vector_q=[]
    for t in vocabulary:
        if t in tf_q:
            vector_q.append(poids_tf(tf_q[t])*calculer_idf(t,index_inverse,N))
        else:
            vector_q.append(0.0)
    return vector_q


def cosine_similarity(v1,v2):
    produit=0.0
    n1=0.0
    n2=0.0
    for a,b in zip(v1,v2):
        produit+=a*b
        n1+=a*a
        n2+=b*b
    n1=math.sqrt(n1)
    n2=math.sqrt(n2)
    if n1==0 or n2==0:
        return 0.0
    score=produit/(n1*n2)
    return score


def construire_vecteurs(documents,vocabulary,index_inverse,N):
    vecteurs={}
    for doc_id in documents:
        vecteurs[doc_id]=document_vector(doc_id,vocabulary,index_inverse,N)
    return vecteurs


def search(query,documents,index_inverse,vocabulary,N,k=5,stemming=False,vecteurs=None):
    if vecteurs is None:
        vecteurs=construire_vecteurs(documents,vocabulary,index_inverse,N)
    vq=query_vector(query,vocabulary,index_inverse,N,stemming)
    resultats=[]
    for doc_id in documents:
        score=cosine_similarity(vq,vecteurs[doc_id])
        if score>0:
            resultats.append((doc_id,score))
    resultats.sort(key=lambda x:(-x[1],int(x[0][1:])))
    if k is None:
        return resultats
    return resultats[:k]


def intersection(list1,list2):
    i,j=0,0
    res=[]
    while i<len(list1) and j<len(list2):
        if list1[i]==list2[j]:
            res.append(list1[i])
            i+=1
            j+=1
        elif list1[i]<list2[j]:
            i+=1
        else:
            j+=1
    return res


def recherche_booleenne(query,index_inverse,stemming=False):
    termes=preprocess(query,stemming)
    if not termes:
        return []
    listes=[]
    for t in termes:
        if t not in index_inverse:
            return []
        listes.append(sorted(index_inverse[t]["postings"],key=lambda d:int(d[1:])))
    listes.sort(key=len)
    res=[int(d[1:]) for d in listes[0]]
    for l in listes[1:]:
        res=intersection(res,[int(d[1:]) for d in l])
    return ["D"+str(x) for x in res]


def afficher_resultats(query,resultats,documents,k):
    print("Query >",query)
    print()
    print(f"TOP-{k} RESULTS")
    print(f"{'Rank':<5} {'DocID':<6} {'Score':<8} Document")
    print("-"*75)
    for r,(doc_id,score) in enumerate(resultats,1):
        print(f"{r:<5} {doc_id:<6} {score:<8.4f} {documents[doc_id]}")
    print()


def exercice2(documents):
    print("========== Exercice 2 ==========")
    for doc_id in ["D2","D12","D21"]:
        texte=documents[doc_id]
        tokens=tokeniser(texte)
        sans=[t for t in tokens if t not in STOPWORDS]
        print(doc_id)
        print("  texte    :",texte)
        print("  tokens   :",tokens)
        print("  -stopw.  :",sans)
        print("  indexes  :",preprocess(texte,True),"(avec stemming)")
    print()


def exercice3(index_inverse):
    print("========== Exercice 3 ==========")
    print(f"{'TERM':<16}{'DF':<5}POSTINGS")
    for t in sorted(index_inverse):
        p=index_inverse[t]["postings"]
        liste=", ".join(f"{d}(tf={p[d]['tf']})" for d in sorted(p,key=lambda d:int(d[1:])))
        print(f"{t:<16}{index_inverse[t]['df']:<5}{liste}")
    print()


def exercice4(index_inverse,N):
    print("========== Exercice 4 ==========")
    print(f"{'Terme':<16}{'DF':<6}{'IDF':<8}")
    for t in ["information","retrieval","vector","boolean","documents","search","embeddings","bm25"]:
        print(f"{t:<16}{index_inverse[t]['df']:<6}{calculer_idf(t,index_inverse,N):<8.4f}")
    df_max=max(index_inverse,key=lambda t:index_inverse[t]["df"])
    df_min=min(index_inverse,key=lambda t:index_inverse[t]["df"])
    idf_max=max(index_inverse,key=lambda t:calculer_idf(t,index_inverse,N))
    nb_min=sum(1 for t in index_inverse if index_inverse[t]["df"]==1)
    print()
    print("DF maximal  :",df_max,"df =",index_inverse[df_max]["df"])
    print("DF minimal  :",df_min,"df =",index_inverse[df_min]["df"],f"({nb_min} termes ont df=1)")
    print("IDF maximal :",idf_max,"idf =",round(calculer_idf(idf_max,index_inverse,N),4))
    print()


def exercice5(index_inverse,N,doc_id="D21"):
    print("========== Exercice 5 ==========")
    print("Document",doc_id)
    termes=[t for t in index_inverse if doc_id in index_inverse[t]["postings"]]
    termes.sort(key=lambda t:-poids_tfidf(t,doc_id,index_inverse,N))
    print(f"{'TERM':<14}{'TF':<4}{'DF':<4}{'IDF':<8}{'TF-IDF':<8}")
    for t in termes:
        tf=index_inverse[t]["postings"][doc_id]["tf"]
        print(f"{t:<14}{tf:<4}{index_inverse[t]['df']:<4}{calculer_idf(t,index_inverse,N):<8.4f}{poids_tfidf(t,doc_id,index_inverse,N):<8.4f}")
    print()


def exercice6(documents,vocabulary,index_inverse,N):
    print("========== Exercice 6 ==========")
    print("taille du vocabulaire :",len(vocabulary))
    for doc_id in ["D1","D2","D3"]:
        v=document_vector(doc_id,vocabulary,index_inverse,N)
        non_nuls={vocabulary[i]:round(x,3) for i,x in enumerate(v) if x!=0}
        print(doc_id,"composantes non nulles :",non_nuls)
        print("   ",[round(x,2) for x in v])
        print("    nulles :",v.count(0.0),"/",len(v))
    print()


def exercice7(vocabulary,index_inverse,N):
    print("========== Exercice 7 ==========")
    for q in ["information retrieval model","quantum retrieval"]:
        vq=query_vector(q,vocabulary,index_inverse,N)
        print("q =",q)
        print("  termes de la requete :",preprocess(q))
        for i,x in enumerate(vq):
            if x!=0:
                print(f"  {vocabulary[i]:<14}{x:.4f}")
        absents=[t for t in preprocess(q) if t not in index_inverse]
        if absents:
            print("  hors vocabulaire (ignores) :",absents)
    print()


def exercice8(documents,vocabulary,index_inverse,N,vecteurs):
    print("========== Exercice 8 ==========")
    q="information retrieval model"
    vq=query_vector(q,vocabulary,index_inverse,N)
    for doc_id in documents:
        print(f"sim(q, {doc_id}) = {cosine_similarity(vq,vecteurs[doc_id]):.4f}")
    print("vecteur nul :",cosine_similarity([0,0,0],[1,2,3]))
    print()


def exercice9(documents,index_inverse,vocabulary,N,vecteurs):
    print("========== Exercice 9 ==========")
    requetes=["information retrieval model","dense retrieval embeddings","inverted index search",
              "boolean retrieval operators","term frequency weighting"]
    for q in requetes:
        res=search(q,documents,index_inverse,vocabulary,N,5,vecteurs=vecteurs)
        afficher_resultats(q,res,documents,5)


def rang_et_score(resultats,doc_id):
    for r,(d,s) in enumerate(resultats,1):
        if d==doc_id:
            return r,s
    return "-",0.0


def exercice10(documents):
    print("========== Exercice 10 ==========")
    q="information retrieval model"
    d_model,d_models="D23","D12"
    print(d_model,":",documents[d_model])
    print(d_models,":",documents[d_models])
    lignes={}
    for nom,st in [("sans",False),("avec",True)]:
        idx=construire_index_enrichi(documents,st)
        voc=sorted(idx)
        N=len(documents)
        res=search(q,documents,idx,voc,N,None,st)
        lignes[nom]=(rang_et_score(res,d_model),rang_et_score(res,d_models))
        print()
        print("--- experience",nom,"normalisation, vocabulaire =",len(voc))
        afficher_resultats(q,res[:5],documents,5)
    print(f"{'Mesure':<36}{'Sans normalisation':<22}{'Avec normalisation':<22}")
    print(f"{'Score du doc contenant model':<36}{lignes['sans'][0][1]:<22.4f}{lignes['avec'][0][1]:<22.4f}")
    print(f"{'Score du doc contenant models':<36}{lignes['sans'][1][1]:<22.4f}{lignes['avec'][1][1]:<22.4f}")
    print(f"{'Rang du doc contenant model':<36}{str(lignes['sans'][0][0]):<22}{str(lignes['avec'][0][0]):<22}")
    print(f"{'Rang du doc contenant models':<36}{str(lignes['sans'][1][0]):<22}{str(lignes['avec'][1][0]):<22}")
    print()


def exercice11(documents,index_inverse,vocabulary,N,vecteurs):
    print("========== Exercice 11 ==========")
    for q in ["dense retrieval embeddings","information retrieval models","search engines documents"]:
        print("Query >",q)
        booleen=recherche_booleenne(q,index_inverse)
        vect=search(q,documents,index_inverse,vocabulary,N,None,vecteurs=vecteurs)
        print("  Booleen AND :",booleen if booleen else "aucun document")
        print("  Vectoriel   :",", ".join(f"{d}({s:.3f})" for d,s in vect[:8]))
        termes=preprocess(q)
        for d,s in vect[:5]:
            presents=[t for t in termes if t in index_inverse and d in index_inverse[t]["postings"]]
            print(f"    {d} contient {len(presents)}/{len(termes)} termes {presents}")
        print()


if __name__=="__main__":
    documents=charger_documents("documents.tsv")
    N=len(documents)
    print("N =",N)
    print()
    exercice2(documents)
    index_inverse=construire_index_enrichi(documents)
    exercice3(index_inverse)
    exercice4(index_inverse,N)
    exercice5(index_inverse,N)
    vocabulary=sorted(index_inverse.keys())
    exercice6(documents,vocabulary,index_inverse,N)
    exercice7(vocabulary,index_inverse,N)
    vecteurs=construire_vecteurs(documents,vocabulary,index_inverse,N)
    exercice8(documents,vocabulary,index_inverse,N,vecteurs)
    exercice9(documents,index_inverse,vocabulary,N,vecteurs)
    exercice10(documents)
    exercice11(documents,index_inverse,vocabulary,N,vecteurs)
