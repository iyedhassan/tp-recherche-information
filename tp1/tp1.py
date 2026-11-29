import re
import time
import math
import random

stopwords={"le","la","les","un","une","de","des","du","et","dans","par","pour","d","l"}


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


def recherche_naive(terme,documents):
    resultats=[]
    for doc_id,texte in documents.items():
        if terme.lower() in texte.lower():
            resultats.append(doc_id)
    return resultats


def tokeniser(texte):
    return re.findall(r"\b\w+\b",texte.lower())


def supprimer_stopwords(tokens):
    resultat=[]
    for t in tokens:
        if t not in stopwords:
            resultat.append(t)
    return resultat


def preprocess(texte):
    tokens=tokeniser(texte)
    tokens=supprimer_stopwords(tokens)
    return tokens


def num(doc_id):
    return int(doc_id[1:])


def construire_index(documents):
    index_inverse={}
    for doc_id,texte in documents.items():
        termes=preprocess(texte)
        for terme in set(termes):
            if terme not in index_inverse:
                index_inverse[terme]=[]
            index_inverse[terme].append(doc_id)
    for terme in index_inverse:
        index_inverse[terme].sort(key=num)
    return index_inverse


def rechercher(terme,index_inverse):
    return index_inverse.get(terme.lower(),[])


def intersection(list1,list2):
    i=0
    j=0
    resultat=[]
    while i<len(list1) and j<len(list2):
        if list1[i]==list2[j]:
            resultat.append(list1[i])
            i+=1
            j+=1
        elif num(list1[i])<num(list2[j]):
            i+=1
        else:
            j+=1
    return resultat


def intersection_compteur(list1,list2):
    i=0
    j=0
    resultat=[]
    nb=0
    while i<len(list1) and j<len(list2):
        nb+=1
        if list1[i]==list2[j]:
            resultat.append(list1[i])
            i+=1
            j+=1
        elif list1[i]<list2[j]:
            i+=1
        else:
            j+=1
    return resultat,nb


def construire_skips(liste):
    n=len(liste)
    pas=int(math.sqrt(n))
    skips={}
    if pas>1:
        for i in range(0,n-pas,pas):
            skips[i]=i+pas
    return skips


def intersection_skips(list1,list2):
    s1=construire_skips(list1)
    s2=construire_skips(list2)
    i=0
    j=0
    resultat=[]
    nb=0
    while i<len(list1) and j<len(list2):
        nb+=1
        if list1[i]==list2[j]:
            resultat.append(list1[i])
            i+=1
            j+=1
        elif list1[i]<list2[j]:
            if i in s1:
                nb+=1
                if list1[s1[i]]<=list2[j]:
                    while i in s1 and list1[s1[i]]<=list2[j]:
                        i=s1[i]
                        if i in s1:
                            nb+=1
                    continue
            i+=1
        else:
            if j in s2:
                nb+=1
                if list2[s2[j]]<=list1[i]:
                    while j in s2 and list2[s2[j]]<=list1[i]:
                        j=s2[j]
                        if j in s2:
                            nb+=1
                    continue
            j+=1
    return resultat,nb


def generer_collection(n,vocab):
    collection={}
    for i in range(1,n+1):
        taille=random.randint(6,15)
        mots=[random.choice(vocab) for _ in range(taille)]
        collection["D"+str(i)]=" ".join(mots)
    return collection


def exercice1(documents):
    print("===== Exercice 1 =====")
    print("Nombre de documents :",len(documents))
    for doc_id,texte in documents.items():
        print(doc_id,":",texte)
    print()


def exercice2(documents):
    print("===== Exercice 2 =====")
    for terme in ["recherche","index","blockchain","requête","moteur"]:
        print(terme,"->",recherche_naive(terme,documents))
    print("attention : 'index' trouve aussi 'indexe' et 'indexation' car on cherche une sous-chaine")
    print()


def exercice3(documents):
    print("===== Exercice 3 =====")
    phrase=documents["D3"]
    tokens=tokeniser(phrase)
    print("phrase :",phrase)
    print("tokens :",tokens)
    print("sans stopwords :",supprimer_stopwords(tokens))
    print()


def exercice4(documents):
    print("===== Exercice 4 =====")
    for doc_id,texte in documents.items():
        print(doc_id,"->",preprocess(texte))
    print()


def exercice5(index_inverse):
    print("===== Exercice 5 =====")
    for terme in sorted(index_inverse):
        print(terme,"->",index_inverse[terme])
    print()


def exercice6(documents,index_inverse):
    print("===== Exercice 6 =====")
    for terme in ["recherche","documents","index","indexation","moteur","requête"]:
        a=recherche_naive(terme,documents)
        b=rechercher(terme,index_inverse)
        print(terme)
        print("  naive  :",a)
        print("  index  :",b)
    print()


def exercice7(index_inverse):
    print("===== Exercice 7 =====")
    tests=[("recherche","documents"),("moteur","recherche"),("permet","documents"),("blockchain","recherche")]
    for t1,t2 in tests:
        docs1=index_inverse.get(t1,[])
        docs2=index_inverse.get(t2,[])
        print(t1,"AND",t2,":",intersection(docs1,docs2))
    print()


def exercice8(documents):
    print("===== Exercice 8 =====")
    random.seed(7)
    vocab=sorted(set(preprocess(" ".join(documents.values()))))
    for i in range(300):
        vocab.append("mot"+str(i))
    requetes=["recherche","index","moteur","blockchain","requête","mot5","mot120","documents"]
    print(f"{'N':>8} | {'naive (s)':>12} | {'index (s)':>12} | {'construction index (s)':>22}")
    for n in [100,1000,10000]:
        coll=generer_collection(n,vocab)
        debut=time.perf_counter()
        for q in requetes:
            recherche_naive(q,coll)
        fin=time.perf_counter()
        t_naive=fin-debut
        debut=time.perf_counter()
        idx=construire_index(coll)
        fin=time.perf_counter()
        t_constr=fin-debut
        debut=time.perf_counter()
        for q in requetes:
            rechercher(q,idx)
        fin=time.perf_counter()
        t_index=fin-debut
        print(f"{n:>8} | {t_naive:>12.6f} | {t_index:>12.6f} | {t_constr:>22.6f}")
    print()


def exercice9(documents):
    print("===== Exercice 9 (bonus) =====")
    random.seed(3)
    frequents=["recherche","documents","moteur","index","requête"]
    coll={}
    for i in range(1,10001):
        mots=[m for m in frequents if random.random()<0.4]
        if random.random()<0.02:
            mots.append("blockchain")
        if random.random()<0.005:
            mots.append("transactions")
        coll["D"+str(i)]=" ".join(mots)
    idx=construire_index(coll)
    paires=[("recherche","documents"),("recherche","blockchain"),("moteur","transactions"),("blockchain","transactions")]
    for t1,t2 in paires:
        l1=[num(d) for d in idx.get(t1,[])]
        l2=[num(d) for d in idx.get(t2,[])]
        r1,c1=intersection_compteur(l1,l2)
        r2,c2=intersection_skips(l1,l2)
        ok="ok" if r1==r2 else "ERREUR"
        print(f"{t1} ({len(l1)}) AND {t2} ({len(l2)}) -> {len(r1)} docs | sans skips : {c1} comparaisons | avec skips : {c2} comparaisons | {ok}")
    print()


def mode_interactif(index_inverse,documents):
    print("===== Tests interactifs (entrée vide pour quitter) =====")
    try:
        while True:
            terme=input("Entrez un terme : ").strip()
            if terme=="":
                break
            print("naive :",recherche_naive(terme,documents))
            print("index :",rechercher(terme,index_inverse))
            terme1=input("Entrez le premier terme : ").lower().strip()
            terme2=input("Entrez le deuxième terme : ").lower().strip()
            docs1=index_inverse.get(terme1,[])
            docs2=index_inverse.get(terme2,[])
            print("Intersection :",intersection(docs1,docs2))
    except EOFError:
        pass


if __name__=="__main__":
    documents=charger_documents("documents.tsv")
    exercice1(documents)
    exercice2(documents)
    exercice3(documents)
    exercice4(documents)
    index_inverse=construire_index(documents)
    exercice5(index_inverse)
    exercice6(documents,index_inverse)
    exercice7(index_inverse)
    exercice8(documents)
    exercice9(documents)
    mode_interactif(index_inverse,documents)
