# Importe Flask (l'application web), render_template (affiche une page HTML) et request (lit les données du formulaire)
from flask import Flask, render_template, request
# Importe joblib pour recharger les objets sauvegardés (.pkl) dans le notebook
import joblib
# Importe pandas pour construire le DataFrame envoyé au modèle
import pandas as pd

# Charge le modèle Arbre de décision entraîné dans le notebook
modeleDT = joblib.load("modeleDT.pkl")
# Charge l'encodeur de la colonne Floor (texte -> code numérique)
le_floor = joblib.load("le_floor.pkl")
# Charge l'encodeur de la colonne AreaLocality (texte -> code numérique)
le_loc = joblib.load("le_loc.pkl")

# Crée l'application Flask
app = Flask(__name__)

# Associe l'adresse "/" (page d'accueil) à la fonction home
@app.route("/")
# Fonction appelée quand on ouvre la page d'accueil
def home():
	# Affiche le formulaire vide (templates/index.html)
	return render_template("index.html")

# Associe l'adresse "/predict" à la fonction predict, uniquement en POST (envoi du formulaire)
@app.route("/predict", methods=["POST"])
# Fonction appelée quand l'utilisateur clique sur "Prédire le loyer"
def predict():
	# Essaie d'exécuter la prédiction ; en cas de problème on passe au bloc except
	try:
		# Lit le nombre de BHK saisi et le convertit en nombre décimal
		BHK = float(request.form["BHK"])
		# Lit la surface (Size) saisie et la convertit en nombre
		Size = float(request.form["Size"])
		# Lit l'étage en texte, enlève les espaces au début et à la fin, puis le convertit en code avec l'encodeur
		Floor = le_floor.transform([request.form["Floor"].strip()])[0]
		# Lit le code du type de surface (1, 2 ou 3) choisi dans la liste
		AreaType = float(request.form["AreaType"])
		# Lit le quartier en texte, enlève les espaces au début et à la fin, puis le convertit en code avec l'encodeur
		AreaLocality = le_loc.transform([request.form["AreaLocality"].strip()])[0]
		# Lit le code de la ville (1 à 6) choisi dans la liste
		City = float(request.form["City"])
		# Lit le code de l'ameublement (1, 2 ou 3)
		FurnishingStatus = float(request.form["FurnishingStatus"])
		# Lit le code du type de locataire préféré (1, 2 ou 3)
		TenantPreferred = float(request.form["TenantPreferred"])
		# Lit le nombre de salles de bain et le convertit en nombre
		Bathroom = float(request.form["Bathroom"])
		# Lit le code du point de contact (1, 2 ou 3)
		PointofContact = float(request.form["PointofContact"])

		# Construit un DataFrame d'une seule ligne avec les mêmes colonnes, dans le même ordre, que X à l'entraînement
		X_nouveau = pd.DataFrame([{
			# Colonnes BHK, Size et Floor
			"BHK": BHK, "Size": Size, "Floor": Floor,
			# Colonne AreaType
			"AreaType": AreaType,
			# Colonne AreaLocality
			"AreaLocality": AreaLocality,
			# Colonne City
			"City": City,
			# Colonne FurnishingStatus
			"FurnishingStatus": FurnishingStatus,
			# Colonne TenantPreferred
			"TenantPreferred": TenantPreferred,
			# Colonne Bathroom
			"Bathroom": Bathroom,
			# Colonne PointofContact
			"PointofContact": PointofContact
		# Ferme le dictionnaire, la liste et le DataFrame
		}])

		# Demande au modèle de prédire le loyer et garde la première (et unique) valeur
		prediction = modeleDT.predict(X_nouveau)[0]
		# Réaffiche la page en lui transmettant la prédiction arrondie à 2 décimales
		return render_template("index.html",
			prediction=round(float(prediction), 2))

	# Intercepte les erreurs de valeur (conversion impossible, texte inconnu de l'encodeur...)
	except ValueError as e:
		# Si l'erreur vient d'un étage ou d'un quartier que l'encodeur n'a jamais vu à l'entraînement
		if "previously unseen labels" in str(e) or "y contains" in str(e):
			# Réaffiche la page avec un message d'erreur clair pour l'utilisateur
			return render_template("index.html",
				erreur="Étage ou quartier inconnu : écris-le exactement comme dans le dataset (ex : '1 out of 3', 'Bandel').")
		# Pour toute autre erreur de valeur, affiche le message d'origine
		return render_template("index.html", erreur=str(e))
	# Intercepte toutes les autres erreurs possibles (champ manquant, problème du modèle...)
	except Exception as e:
		# Réaffiche la page avec le message de l'erreur
		return render_template("index.html", erreur=str(e))

# Vérifie que le fichier est lancé directement (python app.py) et non importé
if __name__ == "__main__":
	# Démarre le serveur Flask en mode debug (rechargement auto et erreurs détaillées)
	app.run(debug=True)