from tp3 import charger_documents,construire_index_enrichi,construire_vecteurs,search

documents=charger_documents("documents.tsv")
index_inverse=construire_index_enrichi(documents)
vocabulary=sorted(index_inverse)
N=len(documents)
vecteurs=construire_vecteurs(documents,vocabulary,index_inverse,N)
k=5

print("="*40)
print("     FIGL SEARCH ENGINE V2")
print("="*40)
print("Documents indexed :",N)
print("Vocabulary size   :",len(vocabulary))
print("commandes : :k 3 | :k 5 | :k 10 | :quit")
print()

while True:
    try:
        query=input("Query > ").strip()
    except EOFError:
        break
    if query=="":
        continue
    if query==":quit":
        break
    if query.startswith(":k"):
        morceaux=query.split()
        if len(morceaux)==2 and morceaux[1] in ("3","5","10"):
            k=int(morceaux[1])
            print("Top-k =",k)
        else:
            print("valeurs possibles : 3, 5 ou 10")
        print()
        continue
    resultats=search(query,documents,index_inverse,vocabulary,N,k,vecteurs=vecteurs)
    print()
    if not resultats:
        print("aucun document trouve")
    for r,(doc_id,score) in enumerate(resultats,1):
        print(f"{r}. {doc_id} score = {score:.4f}")
        print("   ",documents[doc_id])
        print()
    print("-"*40)
