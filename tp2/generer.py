import random
import sys

n=int(sys.argv[1]) if len(sys.argv)>1 else 5000
random.seed(42)

themes={
    "maison":["maison","jardin","terrasse","chambre","cuisine","salon","garage","piscine","toit","porte"],
    "ville":["ville","rue","quartier","marche","voiture","bus","pont","place","immeuble","parc"],
    "nature":["arbre","fleur","riviere","montagne","foret","oiseau","mer","plage","soleil","pluie"],
    "animaux":["chat","chien","cheval","vache","mouton","poule","lapin","poisson","souris","lion"],
}
adjectifs=["grand","petit","belle","vieux","neuf","calme","bruyant","propre","rouge","vert"]
verbes=["dort","court","mange","regarde","traverse","entoure","longe","cache","attend","joue"]

with open("jeux/grand.txt","w",encoding="utf-8") as f:
    for i in range(1,n+1):
        nb_themes=random.choices([1,2,3],weights=[6,3,1])[0]
        choisis=random.sample(list(themes),nb_themes)
        mots=[]
        for th in choisis:
            liste=themes[th]
            poids=[1/(k+1) for k in range(len(liste))]
            mots+=random.choices(liste,weights=poids,k=random.randint(2,4))
        mots.append(random.choice(adjectifs))
        mots.append(random.choice(verbes))
        if random.random()<0.01:
            mots.append("chateau")
        if random.random()<0.004:
            mots.append("phare")
        random.shuffle(mots)
        f.write(f"doc{i}: {' '.join(mots)}\n")

print("jeux/grand.txt genere avec",n,"documents")
