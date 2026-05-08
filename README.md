# Analyse de Sentiments sur Avis Clients Amazon

Projet de Text Mining - Classification automatique des avis clients en **Positif** ou **Negatif** en comparant trois approches : **Bag of Words**, **TF-IDF** et **BERT**.

> Module : Strategies d'exploration de donnees  
> Filiere : Intelligence Artificielle & Sciences des Donnees - 4e annee EMSI Rabat  
> Encadre par : Pr. Idriss BARBARA

---

## Structure du projet

```
projet-detect-sent/
├── Projet_Sentiment_Analysis.ipynb   # Notebook principal (code + resultats)
├── requirements.txt                  # Dependances Python
├── README.md                         # Ce fichier
└── .gitignore
```

---

## Guide d'installation complet (de zero)

### Etape 1 : Installer Python

1. Telecharger Python 3.10+ depuis [python.org](https://www.python.org/downloads/)
2. Pendant l'installation, **cocher "Add Python to PATH"**
3. Verifier l'installation :
   ```bash
   python --version
   ```
   Vous devez voir `Python 3.10.x` ou plus recent.

### Etape 2 : Cloner le projet

```bash
git clone https://github.com/othmanedhilou/sentiment-analysis-amazon-reviews.git
cd sentiment-analysis-amazon-reviews
```

### Etape 3 : Creer un environnement virtuel (recommande)

```bash
# Creer l'environnement
python -m venv venv

# Activer l'environnement
# Sur Windows :
venv\Scripts\activate
# Sur Mac/Linux :
source venv/bin/activate
```

### Etape 4 : Installer les dependances

```bash
pip install -r requirements.txt
```

Cela installe : pandas, numpy, scikit-learn, matplotlib, seaborn, nltk, wordcloud, gensim, transformers, torch, jupyter.

### Etape 5 : Telecharger les donnees NLTK

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt'); nltk.download('punkt_tab')"
```

### Etape 6 : Telecharger le dataset

#### Option A : Via Kaggle CLI (recommande)

1. Creer un compte sur [kaggle.com](https://www.kaggle.com)
2. Aller dans **Account > API > Create New Token** pour telecharger `kaggle.json`
3. Placer `kaggle.json` dans :
   - Windows : `C:\Users\<VotreNom>\.kaggle\kaggle.json`
   - Mac/Linux : `~/.kaggle/kaggle.json`
4. Telecharger le dataset :
   ```bash
   kaggle datasets download -d yasserh/amazon-product-reviews-dataset --unzip
   ```
5. Renommer le fichier :
   ```bash
   # Windows
   rename 7817_1.csv amazon_reviews.csv
   # Mac/Linux
   mv 7817_1.csv amazon_reviews.csv
   ```

#### Option B : Manuellement

1. Aller sur [Amazon Product Reviews Dataset](https://www.kaggle.com/datasets/yasserh/amazon-product-reviews-dataset)
2. Cliquer sur **Download**
3. Extraire le ZIP
4. Renommer `7817_1.csv` en `amazon_reviews.csv`
5. Placer le fichier dans le dossier du projet

### Etape 7 : Lancer le notebook

```bash
jupyter notebook Projet_Sentiment_Analysis.ipynb
```

Ou avec VS Code :
1. Ouvrir le dossier dans VS Code
2. Installer l'extension **Jupyter**
3. Ouvrir `Projet_Sentiment_Analysis.ipynb`
4. Cliquer sur **Run All** pour executer toutes les cellules

---

## Contenu du notebook

| Partie | Description |
|--------|-------------|
| **A** | Chargement et exploration des donnees (taille, colonnes, valeurs manquantes, distribution des classes, longueur des avis) |
| **B** | Pretraitement des textes (minuscules, ponctuation, chiffres, stopwords, tokenisation, lemmatisation) |
| **C** | Representation Bag of Words (matrice documents-termes, mots frequents) |
| **D** | Representation TF-IDF (matrice, termes discriminants) |
| **E** | Classification classique : Naive Bayes, Logistic Regression, SVM avec BoW et TF-IDF |
| **F** | Analyse contextuelle avec BERT (DistilBERT pre-entraine) |
| **G** | Comparaison des methodes (tableau comparatif, graphiques) |
| **H** | Visualisations (matrices de confusion, courbes ROC, WordClouds, histogrammes) |
| **I** | Discussion scientifique (ironie, multilingue, temps reel) |

---

## Resultats attendus

Le notebook compare 7 configurations :

| Modele | Representation |
|--------|---------------|
| Naive Bayes | BoW |
| Logistic Regression | BoW |
| SVM | BoW |
| Naive Bayes | TF-IDF |
| Logistic Regression | TF-IDF |
| SVM | TF-IDF |
| DistilBERT | Embeddings contextuels |

Metriques evaluees : Accuracy, Precision, Recall, F1-score, temps d'execution.

---

## Technologies utilisees

- **Python 3.10+**
- **scikit-learn** : modeles de classification (Naive Bayes, Logistic Regression, SVM)
- **NLTK** : pretraitement NLP (tokenisation, lemmatisation, stopwords)
- **Hugging Face Transformers** : modele BERT pre-entraine
- **matplotlib / seaborn** : visualisations
- **WordCloud** : nuages de mots

---

## Remarques

- Le dataset (~18 Mo) n'est pas inclus dans le repo. Suivez l'etape 6 pour le telecharger.
- L'execution de la partie BERT peut prendre plusieurs minutes sur CPU.
- Le notebook est deja execute avec tous les resultats visibles sans avoir besoin de le re-executer.
