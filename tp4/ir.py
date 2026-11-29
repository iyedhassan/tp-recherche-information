import re
import math

STOPWORDS={"a","an","the","and","or","not","of","to","in","on","for","as","is","are","be","by",
           "it","its","their","that","this","with","without","over","each","how","many","such",
           "any","while","before","during","into","from","at","which","what","when","then","have",
           "has","since","after","but","more","also","all","can","we","so","only","every","than","some","there","here"}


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


def tokeniser(text):
    return re.findall(r"\b\w+\b",text.lower())


def preprocess(text,stopwords=True):
    tokens=tokeniser(text)
    if stopwords:
        tokens=[t for t in tokens if t not in STOPWORDS]
    return tokens


def construire_index_enrichi(documents,stopwords=True):
    index_inverse={}
    for doc_id,texte in documents.items():
        for t in preprocess(texte,stopwords):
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
    return math.log10(N/index_inverse[terme]["df"])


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
    return poids_tf(info["tf"])*calculer_idf(terme,index_inverse,N)


def construire_vecteurs(documents,vocabulary,index_inverse,N):
    vecteurs={}
    for doc_id in documents:
        vecteurs[doc_id]=[poids_tfidf(t,doc_id,index_inverse,N) for t in vocabulary]
    return vecteurs


def query_vector(query,vocabulary,index_inverse,N):
    tf_q={}
    for t in preprocess(query):
        tf_q[t]=tf_q.get(t,0)+1
    return [poids_tf(tf_q[t])*calculer_idf(t,index_inverse,N) if t in tf_q else 0.0 for t in vocabulary]


def cosine_similarity(v1,v2):
    produit=0.0
    n1=0.0
    n2=0.0
    for a,b in zip(v1,v2):
        produit+=a*b
        n1+=a*a
        n2+=b*b
    if n1==0 or n2==0:
        return 0.0
    return produit/(math.sqrt(n1)*math.sqrt(n2))


def num(doc_id):
    return int(doc_id[1:])


def search(query,documents,index_inverse,vocabulary,N,k=5,vecteurs=None):
    if vecteurs is None:
        vecteurs=construire_vecteurs(documents,vocabulary,index_inverse,N)
    vq=query_vector(query,vocabulary,index_inverse,N)
    res=[]
    for doc_id in documents:
        s=cosine_similarity(vq,vecteurs[doc_id])
        if s>0:
            res.append((doc_id,s))
    res.sort(key=lambda x:(-x[1],num(x[0])))
    return res if k is None else res[:k]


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


def recherche_booleenne(query,index_inverse):
    termes=list(dict.fromkeys(preprocess(query)))
    if not termes:
        return []
    listes=[]
    for t in termes:
        if t not in index_inverse:
            return []
        listes.append(sorted(num(d) for d in index_inverse[t]["postings"]))
    listes.sort(key=len)
    res=listes[0]
    for l in listes[1:]:
        res=intersection(res,l)
    return ["D"+str(x) for x in res]
