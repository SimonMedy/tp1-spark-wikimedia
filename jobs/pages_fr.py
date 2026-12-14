import sys
from pyspark import SparkConf, SparkContext

jour = sys.argv[1] if len(sys.argv) > 1 else "20261101"
chemin = f"/work/data/pageviews/{jour}/*.gz"

conf = SparkConf().setAppName(f"pages_fr_{jour}")
sc = SparkContext(conf=conf)
sc.setLogLevel("WARN")


def est_valide(champs):
    return (
        len(champs) >= 3
        and champs[0] in ("fr", "fr.m")
        and champs[1] != ""
        and champs[1] != "-"
        and ":" not in champs[1]
        and champs[2].isdigit()
    )


lignes = sc.textFile(chemin)

vues_par_page = (
    lignes.map(lambda l: l.split(" "))
    .filter(est_valide)
    .map(lambda c: (c[1], int(c[2])))
    .reduceByKey(lambda a, b: a + b)
    .cache()
)

# Q1 : nombre de pages distinctes vues sur les 24 heures
nb_pages = vues_par_page.count()
print(f"Q1 - Pages distinctes : {nb_pages}")

# Q2 : nombre total de vues sur ces pages
total_vues = vues_par_page.map(lambda x: x[1]).sum()
print(f"Q2 - Total des vues : {total_vues}")

# Q3 : top 10 des articles les plus vus
top_10 = vues_par_page.takeOrdered(10, key=lambda x: -x[1])
print("Q3 - Top 10 des articles les plus vus :")
for i, (page, vues) in enumerate(top_10, 1):
    print(f"  {i}. {page} : {vues}")

# Q4 : total des vues par nombre de mots dans le titre
par_nb_mots = (
    vues_par_page.map(lambda x: (len(x[0].split("_")), x[1]))
    .reduceByKey(lambda a, b: a + b)
    .collect()
)
print("Q4 - Vues par nombre de mots dans le titre :")
for nb_mots, vues in sorted(par_nb_mots):
    print(f"  {nb_mots} mot(s) : {vues}")

sc.stop()
