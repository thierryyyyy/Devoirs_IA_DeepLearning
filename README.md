# Devoirs d’intelligence artificielle — Deep Learning

**Étudiant :** Thierry Hariniaina  
**Formation :** Intelligence Artificielle, M1 Tuléar

Ce repository rassemble les quatre travaux réalisés avec PyTorch dans le cadre du devoir de deep learning. Chaque notebook présente une famille de modèles différente : reconstruction d’images, classification de sentiment, classification d’images et génération adversariale.

## Contenu du repository

| Dossier ou fichier | Description |
|---|---|
| `notebooks/01_Autoencoder_MNIST.ipynb` | Autoencodeur dense pour reconstruire des chiffres MNIST |
| `notebooks/02_RNN_Rotten_Tomatoes.ipynb` | RNN simple pour classifier le sentiment de critiques de films |
| `notebooks/03_CNN_CIFAR10.ipynb` | CNN pour classifier les images CIFAR-10 |
| `notebooks/04_GAN_MNIST.ipynb` | GAN dense pour générer des images de chiffres MNIST |
| `rapport/Analyse_comparative.md` | Analyse des méthodes, résultats et limites |
| `figures/` | Figures représentatives extraites des notebooks |
| `space/` | Sources de la présentation Static publiée sur Hugging Face Spaces |
| `requirements.txt` | Dépendances Python nécessaires |

## Résultats principaux

| Modèle | Résultat enregistré |
|---|---|
| Autoencodeur MNIST | MSE d’entraînement finale : `0.0147` |
| RNN Rotten Tomatoes | Accuracy test : `0.5084` |
| CNN CIFAR-10 | Accuracy test : `0.7350` |
| GAN MNIST | Générations encore bruitées après 20 époques |

Les métriques ne sont pas directement comparables, car les tâches et les fonctions de perte sont différentes. Le rapport explique leur interprétation et les améliorations proposées.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
# .venv\\Scripts\\activate    # Windows
pip install -r requirements.txt
```

Les notebooks peuvent être ouverts avec Jupyter ou Google Colab. Les datasets sont téléchargés automatiquement dans le dossier `./data` au premier lancement ; ils ne sont donc pas inclus dans le repository.

```bash
jupyter notebook
```

Il est recommandé d’exécuter les cellules dans l’ordre. Les résultats enregistrés dans les notebooks correspondent à une exécution sur CPU et peuvent varier légèrement lors d’une nouvelle exécution, car aucune graine aléatoire n’était fixée dans la version initiale.

## Démonstration en ligne

La présentation interactive des quatre travaux est disponible sur Hugging Face Spaces :

[Ouvrir la démonstration en ligne](https://huggingface.co/spaces/ThierryHariniaina/devoirs-ia-demo)

Cette Space Static présente les architectures, métriques, figures et prédictions déjà obtenues. Les notebooks restent disponibles dans ce repository pour reproduire les entraînements.

## Remarque sur le repository initial

L’URL GitHub communiquée au départ — `https://github.com/thierryyyyy/Devoirs_IA` — renvoyait une page 404 lors de la préparation. Le dépôt public de remise est disponible à l’adresse `https://github.com/thierryyyyy/Devoirs_IA_DeepLearning`.
