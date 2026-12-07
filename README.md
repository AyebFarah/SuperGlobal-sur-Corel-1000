# SuperGlobal sur Corel-1000

**Recherche d’images par le contenu (CBIR)** à partir de descripteurs globaux uniquement.

**Équipe :** Meriem Melki · Farah Ayeb · Hanine Ben Amor  
**Module :** Moteur de recherche d’images par Deep Learning — analyse d’articles scientifiques

Ce dépôt reprend le notebook `projet-cbir.ipynb` : reproduction de **SuperGlobal** et application à la base **Corel-1000** (10 classes, 1000 images).

Les figures ci-dessous sont celles générées par l’exécution du notebook.

---

## Article lu

Le travail s’appuie sur la lecture de :

> **Shihao Shao**, **Kaifeng Chen**, **Arjun Karpur**, **Qinghua Cui**, **Bingyi Cao**  
> *Global Features are All You Need for Image Retrieval and Reranking*  
> Peking University & Google Research, **ICCV 2023**  
> [arXiv:2307.13321](https://arxiv.org/abs/2307.13321)

L’article montre qu’on peut faire **la recherche et le reranking** avec uniquement des **descripteurs globaux** (un vecteur par image), sans points d’intérêt locaux ni RANSAC.

---

## Idée

Un moteur CBIR classique a deux étapes :

| Étape | Descripteurs | Avantage | Inconvénient |
|---|---|---|---|
| Recherche | globaux (1 vecteur / image) | rapide, peu de mémoire | moins précis |
| Reranking du top-M | locaux + géométrie | plus précis | coûteux en temps et en mémoire |

**SuperGlobal** améliore le pooling global (GeM+, Regional-GeM, Scale-GeM) puis reclasse le top-M en exploitant le **voisinage** des descripteurs globaux (diffusion / expansion de requête).

### Adaptation à Corel-1000

| | Article | Ce projet |
|---|---|---|
| Tâche | instances (même monument) | **catégories** (même classe) |
| Bases | ROxford, RParis | Corel-1000 (10 × 100 images) |
| Backbone | CVNet / ResNet-101, GLDv2 | ResNet-50 ImageNet + fine-tuning **ArcFace + GeM** |
| Pertinence | même monument | même classe que la requête |

Pipeline implémenté :

![Pipeline SuperGlobal](docs/readme_figures/01_pipeline_superglobal.png)

---

## Base d’images

Classes : `beaches`, `bus`, `dinosaurs`, `elephants`, `flowers`, `foods`, `horses`, `monuments`, `mountains_and_snow`, `peolpe_and_villages_in_Africa`.

![Aperçu des classes](docs/readme_figures/03_apercu_classes.jpg)

Découpage **stratifié** (graine 42) : **50 images / classe** pour l’entraînement (réglage de \(p\), \(p_r\), \(p_{ms}\) compris), **50 images / classe** pour le test. Chaque requête de test est comparée aux 499 autres (49 images pertinentes).

![Répartition train / test](docs/readme_figures/05_split_train_test.png)

![Statistiques de la base](docs/readme_figures/04_stats_base.jpg)

---

## Modèle

- **ResNet-50** jusqu’à `layer4` → carte \(D\) (2048 canaux)
- **GeM** avec \(p\) apprenable, puis projection (**whitening**) vers 512 dimensions
- Perte **ArcFace** (échelle \(s=30\), marge \(m=0{,}2\))
- Inférence **multi-échelle** : \(\{0{,}707,\;1,\;1{,}414\}\)

Pendant l’entraînement, \(p\) baisse légèrement (\(3{,}0 \to 2{,}98\)), comme le décrit l’article (la perte à marge pousse \(p\) vers le bas). Le mAP indicatif sur le test passe d’environ **94 %** à **97 %**.

![Courbes d’entraînement](docs/readme_figures/06_entrainement.jpg)

Cartes d’activation (moyenne des canaux de \(D\)) et effet du pooling :

![Cartes d’activation](docs/readme_figures/07_cartes_activation.jpg)

![Illustration du pooling GeM / Regional-GeM](docs/readme_figures/08_illustration_pooling.jpg)

Les paramètres de pooling sont réglés **uniquement sur le train** (grille, comme dans l’article) :

![Réglage de p, pr, pms](docs/readme_figures/09_reglage_parametres.jpg)

Valeurs retenues ici : \(p = 2{,}0\), \(p_r = 3{,}5\), \(p_{ms} = 1{,}0\) (moyenne sur les échelles). Reranking : \(M=99\), \(K=9\), \(\beta=0{,}15\).

---

## Résultats (500 requêtes de test)

### Ablation

| Méthode | mAP | P@10 | P@20 | R@100 |
|---|---:|---:|---:|---:|
| 0. ResNet ImageNet + GeM (\(p=3\)), sans entraînement | 89,7 | 94,4 | 93,7 | 95,1 |
| 1. + ArcFace, GeM \(p\) appris (1 échelle) | 97,5 | 98,1 | 98,0 | 98,8 |
| 2. + multi-échelle (moyenne) | 97,6 | 98,1 | 98,1 | 98,9 |
| 3. + GeM+ (\(p\) réglé) | 97,7 | 98,3 | 98,2 | 99,0 |
| 4. + Regional-GeM | 97,7 | 98,3 | 98,2 | 98,9 |
| 5. + Scale-GeM = SuperGlobal (recherche) | 97,7 | 98,3 | 98,2 | 98,9 |
| 6. + SuperGlobal reranking | **98,0** | 98,2 | 98,2 | 98,9 |

L’**entraînement ArcFace** apporte l’essentiel (**+7,8 pt**). Regional-GeM et Scale-GeM n’aident presque pas sur Corel (images de taille homogène, scènes dominantes). Le **reranking** ajoute **+0,3 pt**, gain significatif (IC 95 % : \([+0{,}17, +0{,}45]\) ; 183 requêtes améliorées, 45 dégradées).

![Ablation mAP](docs/readme_figures/10_ablation_map.jpg)

![Courbes P–R, P@k, R@k](docs/readme_figures/11_courbes_pr_pk_rk.jpg)

![Distribution des AP](docs/readme_figures/12_distribution_ap.png)

### Par classe et confusions

Classes les plus difficiles : **people and villages in Africa** (~89 % d’AP) et **beaches** (~95 %). Confusion principale : villages d’Afrique ↔ plages.

![AP par classe](docs/readme_figures/13_ap_par_classe.jpg)

![Confusion des 10 premiers résultats](docs/readme_figures/14_confusion_classes.jpg)

Les matrices de similarité deviennent **bloc-diagonales** après SuperGlobal ; le t-SNE sépare mieux les 10 classes.

![Matrices de similarité](docs/readme_figures/15_matrices_similarite.jpg)

![t-SNE](docs/readme_figures/22_tsne.jpg)

### Reranking : avant / après

Cadre **vert** = même classe que la requête, **rouge** = erreur.

![Gain AP par requête](docs/readme_figures/16_reranking_avant_apres.png)

Requête avec le plus grand gain :

![Plus grand gain](docs/readme_figures/17_exemple_plus_grand_gain.jpg)

Pire requête :

![Pire requête](docs/readme_figures/18_exemple_pire_requete.jpg)

Requête aléatoire :

![Requête aléatoire](docs/readme_figures/19_exemple_requete_aleatoire.jpg)

Sensibilité à \(K\), \(\beta\), \(M\) :

![Sensibilité du reranking](docs/readme_figures/20_sensibilite_reranking.jpg)

### Coût

Recherche ≈ **0,03 ms / requête**, reranking ≈ **1,4 ms / requête**, descripteurs ≈ **1 Mo** pour 500 images (vecteurs globaux 512-D).

![Temps de calcul](docs/readme_figures/21_temps_calcul.png)

### Protocole Corel « 1000 requêtes » (indicatif)

Toutes les images servent de requête : SuperGlobal + reranking atteint environ **99,1 %** de mAP. Ce chiffre est **optimiste** (500 images ont servi à l’entraînement). La référence du projet reste le **test à 500 requêtes**.

---

## Limites

- SuperGlobal vise la recherche d’**instances** ; Corel est une base de **catégories**.
- Petite base (1000 images), un seul découpage.
- Fine-tuning sur 500 images seulement (risque de sur-apprentissage) ; pas les poids CVNet ni ResNet-101 de l’article.
- Le reranking n’écarte pas les faux voisins : il peut dégrader les classes déjà confondues.

---

## Exécution

Le notebook a été conçu pour **Kaggle** (GPU recommandé). Dépendances : PyTorch, torchvision, scikit-learn, seaborn, matplotlib, Pillow, tqdm.

1. Placer la base Corel (sous-dossiers par classe, ou fichiers `0.jpg` … `999.jpg`).
2. Ouvrir `projet-cbir.ipynb`.
3. Ajuster `DATA_DIR` / chemins Kaggle si besoin, puis exécuter les cellules.

Les figures et descripteurs sont écrits dans `outputs/` (`OUT_DIR`).

---

## Fichiers

| Fichier | Rôle |
|---|---|
| `projet-cbir.ipynb` | Expérience complète (méthode, entraînement, ablation, figures) |
| `docs/readme_figures/` | Figures du notebook utilisées dans ce README |

---

## Références

1. S. Shao, K. Chen, A. Karpur, Q. Cui, B. Cao — *Global Features are All You Need for Image Retrieval and Reranking*, ICCV 2023.
2. F. Radenović, G. Tolias, O. Chum — *Fine-tuning CNN Image Retrieval with No Human Annotation* (GeM), TPAMI 2019.
3. J. Deng et al. — *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*, CVPR 2019.
4. J. Z. Wang, J. Li, G. Wiederhold — SIMPLIcity / base Corel, TPAMI 2001.
