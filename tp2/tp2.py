import re
import sys
import math

stopwords={"le","la","les","l","un","une","de","des","du","d","et","est","a","au","aux",
           "en","dans","sur","avec","pour","par","sans","son","ses","se","qui","que"}


def charger(chemin):
    documents={}
    with open(chemin,encoding="utf-8") as f:
        for ligne in f:
            ligne=ligne.strip()
            if ligne=="":
                continue
            if "\t" in ligne:
                doc,texte=ligne.split("\t",1)
            else:
                doc,texte=ligne.split(":",1)
            doc_id=int(re.sub(r"\D","",doc))
            documents[doc_id]=texte.strip()
    return documents


def termes(texte):
    mots=re.findall(r"\w+",texte.lower())
    return [m for m in mots if m not in stopwords]


def construire_index(documents):
    index_inverse={}
    for doc_id in sorted(documents):
        for t in set(termes(documents[doc_id])):
            index_inverse.setdefault(t,[]).append(doc_id)
    return index_inverse


def intersection(list1,list2):
    i,j=0,0
    result=[]
    nb=0
    while i<len(list1) and j<len(list2):
        nb+=1
        if list1[i]==list2[j]:
            result.append(list1[i])
            i+=1
            j+=1
        elif list1[i]<list2[j]:
            i+=1
        else:
            j+=1
    return result,nb


def sauts(liste):
    n=len(liste)
    pas=int(math.sqrt(n))
    tab=[None]*n
    if pas>=2:
        for i in range(0,n-pas,pas):
            tab[i]=i+pas
    return tab


def intersection_sauts(list1,list2):
    s1=sauts(list1)
    s2=sauts(list2)
    i,j=0,0
    result=[]
    nb=0
    while i<len(list1) and j<len(list2):
        nb+=1
        if list1[i]==list2[j]:
            result.append(list1[i])
            i+=1
            j+=1
        elif list1[i]<list2[j]:
            if s1[i] is not None:
                nb+=1
                if list1[s1[i]]<=list2[j]:
                    while s1[i] is not None and list1[s1[i]]<=list2[j]:
                        i=s1[i]
                    continue
            i+=1
        else:
            if s2[j] is not None:
                nb+=1
                if list2[s2[j]]<=list1[i]:
                    while s2[j] is not None and list2[s2[j]]<=list1[i]:
                        j=s2[j]
                    continue
            j+=1
    return result,nb


def afficher_index(index_inverse,limite=None):
    cles=sorted(index_inverse)
    if limite:
        cles=sorted(index_inverse,key=lambda t:-len(index_inverse[t]))[:limite]
    for t in cles:
        print(f"  {t:<15} {index_inverse[t]}")


def tester(index_inverse,terme1,terme2):
    docs1=index_inverse.get(terme1,[])
    docs2=index_inverse.get(terme2,[])
    r1,c1=intersection(docs1,docs2)
    r2,c2=intersection_sauts(docs1,docs2)
    if len(r1)>20:
        affiche=str(r1[:20])[:-1]+", ...]"
    else:
        affiche=str(r1)
    print(f"{terme1} ({len(docs1)}) AND {terme2} ({len(docs2)})")
    print(f"  Intersection : {affiche}  ({len(r1)} documents)")
    print(f"  comparaisons sans sauts : {c1} | avec sauts : {c2} | meme resultat : {r1==r2}")


if __name__=="__main__":
    chemin=sys.argv[1] if len(sys.argv)>1 else "documents.txt"
    documents=charger(chemin)
    index_inverse=construire_index(documents)
    print("fichier :",chemin)
    print("documents :",len(documents),"| termes :",len(index_inverse))
    print("index inverse :")
    if len(index_inverse)>40:
        print("  (20 termes les plus frequents)")
        afficher_index(index_inverse,20)
    else:
        afficher_index(index_inverse)
    print()
    frequents=sorted(index_inverse,key=lambda t:-len(index_inverse[t]))
    rares=[t for t in frequents if len(index_inverse[t])>=2][-3:]
    paires=[(frequents[0],frequents[1]),(frequents[0],frequents[2]),(frequents[0],rares[-1]),(frequents[1],"inexistant")]
    print("tests automatiques :")
    for a,b in paires:
        tester(index_inverse,a,b)
    print()
    try:
        while True:
            terme1=input("Entrez le premier terme : ").strip().lower()
            if terme1=="":
                break
            terme2=input("Entrez le deuxième terme : ").strip().lower()
            tester(index_inverse,terme1,terme2)
    except EOFError:
        pass
