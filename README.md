# SuperGlobal sur Corel-1000

**Recherche d'images par le contenu (CBIR) avec des descripteurs globaux uniquement**
*Analyse et reproduction de Shao et al., ICCV 2023, sur la base Corel-1000*

**Équipe :** Meriem Melki · Farah Ayeb · Hanine Ben Amor


**Encadrante :** Wided Miled Souid


**Module :** Moteur de recherche d'images par Deep Learning (analyse d'articles scientifiques), décembre 2026

Notebook : [`superglobal-cbir.ipynb`](superglobal-cbir.ipynb) · Présentation : [`docs/Presentation_SuperGlobal.pdf`](docs/Presentation_SuperGlobal.pdf)

---

## En bref

| | |
|---|---|
| **Méthode** | SuperGlobal : pooling **et** reranking à partir de descripteurs globaux, sans descripteurs locaux ni RANSAC |
| **Base** | Corel-1000 : 10 classes × 100 images (384 × 256) |
| **Protocole** | 500 images d'entraînement / 500 de test, 500 requêtes de test (49 images pertinentes chacune) |
| **Résultat** | mAP de **89,7 % → 98,0 %** (+8,3 points) |
| **Coût** | reranking ≈ **1,44 ms / requête** · descripteurs ≈ **1 Mo** pour 500 images |

> « Des descripteurs globaux bien appris suffisent. »

## Sommaire

1. [La méthode SuperGlobal](#1-la-méthode-superglobal) : contexte, article, architecture
2. [Implémentation sur Corel-1000](#2-implémentation-sur-corel-1000) : adaptation, modèle, données, entraînement
3. [Résultats et perspectives](#3-résultats-et-perspectives) : ablation, analyse, limites, améliorations
4. [Exécution](#4-exécution) · [Fichiers](#fichiers) · [Références](#références)

---

## 1. La méthode SuperGlobal

### 1.1 Recherche d'images par le contenu

En **CBIR** (*Content-Based Image Retrieval*), on donne une image en entrée et le système renvoie les images les plus ressemblantes de la base.

- Aucun mot-clé : seul le contenu visuel compte (couleurs, formes, objets).
- Les descripteurs de la base sont calculés une seule fois, à l'avance ; seule la requête est traitée en ligne.
- Exemples : Google Lens, « produits similaires » sur un site de vente.

**De l'image au descripteur.** Un CNN (ResNet) transforme l'image 384 × 256 × 3 en une **carte de caractéristiques D** de 12 × 8 × 2048. Chaque canal est spécialisé dans un motif (roue, ciel, fourrure…). Le **pooling** résume ensuite chaque canal en un seul nombre, ce qui donne un vecteur de 2048 valeurs : le descripteur global.

> La carte D indique *où* se trouve chaque motif ; le descripteur dit seulement *quels* motifs sont présents.

### 1.2 Descripteur global ou descripteurs locaux

| | Descripteur global | Descripteurs locaux |
|---|---|---|
| Nombre par image | 1 vecteur | des centaines |
| Comparaison | 1 produit scalaire | correspondances point par point + géométrie |
| Vitesse | très rapide | lente |
| Mémoire | quelques Ko par image | plus de 1 Mo par image |
| Précision | bonne | très bonne |

La recherche classique se fait **en deux étapes** :
1. **Recherche globale** : on compare la requête à toute la base avec le descripteur global, ce qui donne rapidement un premier classement.
2. **Reranking local** : on reprend le top-M, on vérifie les points locaux et leur disposition, puis on réordonne.

Le reranking local est précis mais coûteux. Avec CVNet sur ROxford, il faut **≈ 24 s par requête** pour reclasser le top-400, et **27 Go** de mémoire pour seulement 5 000 images.

### 1.3 L'article étudié

> **S. Shao, K. Chen, A. Karpur, Q. Cui, A. Araujo, B. Cao**
> *Global Features are All You Need for Image Retrieval and Reranking*
> Peking University & Google Research, **ICCV 2023** · [arXiv:2307.13321](https://arxiv.org/abs/2307.13321)

**Idée principale :** faire **les deux étapes avec des descripteurs globaux uniquement**.

L'article apporte deux contributions :
1. **SuperGlobal pooling** : un meilleur descripteur global (GeM+, Regional-GeM, Scale-GeM)
2. **SuperGlobal reranking** : un reranking sans descripteurs locaux

### 1.4 Le pooling GeM

Le GeM (*Generalized Mean*) se situe entre la moyenne et le maximum, et se règle avec un paramètre $p$ :

$$g = W\left(\frac{1}{H_dW_d}\sum_{h,w} D_{h,w}^{\,p}\right)^{1/p} + b$$

- $p = 1$ donne la moyenne (l'objet est « dilué » dans le fond) ; un grand $p$ s'approche du maximum (seule la case la plus forte compte).
- $W, b$ forment une couche de **whitening** qui réduit le vecteur à 512 valeurs : plus compact, moins redondant.

### 1.5 Le constat qui motive GeM+

- **$p$ diminue pendant l'entraînement** (figure 2 de l'article). Partant de $p = 3$, la perte à marge ArcFace le fait descendre vers 2,8 / 2,35 / 2,1 pour des marges de 0 / 0,1 / 0,2. En début d'entraînement, une zone forte peut être du bruit, donc le réseau préfère regarder partout (petit $p$). En fin d'entraînement, l'apprentissage devient trop lent pour faire remonter $p$.
- **Le bon $p$ pour la recherche est toujours plus grand** (figure 3) : environ **2 de plus** que le $p$ fixé à l'entraînement. Entraînement et recherche n'ont pas besoin du même $p$.

### 1.6 Les trois modules de SuperGlobal pooling

| Module | Problème | Idée | Valeur dans l'article |
|---|---|---|---|
| **GeM+** | le $p$ appris est sous-optimal pour la recherche | réajuster $p$ **après** l'entraînement, par grille (pas de 1 puis de 0,1) | $p = 4{,}6$ (+6,5 pts de mAP sur ROxford Hard) |
| **Regional-GeM** | le GeM oublie ce qu'il y a autour d'un motif | chaque case résume sa fenêtre 3 × 3 par un petit GeM ($p_r$) → carte $M$, puis GeM sur $(M+D)/2$ | $p_r = 2{,}5$ |
| **Scale-GeM** | un objet peut être petit ou grand | 3 tailles (× 0,7 ; × 1 ; × 1,4), puis on combine les 3 descripteurs par un GeM ($p_{ms}$) | $p_{ms} = \infty$ (max) |

$$g_r = W\left(\frac{1}{H_dW_d}\sum_{h,w}\left(\frac{M_{h,w}+D_{h,w}}{2}\right)^{p}\right)^{1/p} + b
\qquad
g_{ms} = \left(\frac{1}{N}\sum_{s=1}^{N}(g_s+\zeta_s)^{p_{ms}}\right)^{1/p_{ms}} - \zeta_s$$

### 1.7 SuperGlobal reranking

L'idée vient de deux techniques plus anciennes, elles aussi fondées sur des descripteurs globaux :
- **QE** (*Query Expansion*) améliore la requête, mais il faut relancer une recherche sur toute la base.
- **DBA** (*Database-side Augmentation*) améliore la base, mais il faut comparer toutes les images entre elles et tout recalculer si la base change.

SuperGlobal applique **les deux idées en miniature, seulement sur le top-M**, au moment de la requête :

1. **Choisir les candidats** : le top-M ($M = 400$) et, pour chaque image, ses $K = 9$ voisins (requête comprise).
2. **Raffiner la base** : chaque image devient la moyenne pondérée d'elle-même et de ses voisins (poids $\beta \times$ similarité, $\beta = 0{,}15$).
   $g_{dr} = \dfrac{g_d + \sum_{i=1}^{K}\beta\,(g_d\cdot g_i)\,g_i}{1+\sum_{i=1}^{K}\beta\,(g_d\cdot g_i)}$
3. **Étendre la requête et reclasser** : la requête étendue $g_{qe}$ est le max des voisins raffinés, et le score vaut $S = (S_1 + S_2)/2$ avec
   - $S_1 = g_q \cdot g_{dr}$ (requête d'origine contre image raffinée, l'idée de DBA)
   - $S_2 = g_{qe} \cdot g_d$ (requête étendue contre image d'origine, l'idée de QE)

Coût : **0,37 ms par requête**, contre 24 s pour CVNet.

### 1.8 Résultats rapportés dans l'article

mAP (%), M = Medium, H = Hard (tableaux 1 et 2 de l'article), ResNet-101 :

| Méthode | ROxf M | RPar M | ROxf H | RPar H |
|---|---:|---:|---:|---:|
| CVNet, global | 80,2 | 90,3 | 63,1 | 79,1 |
| SuperGlobal, sans reranking | 85,3 | 92,1 | 72,1 | 83,5 |
| CVNet + reranking local | 87,2 | 91,2 | 75,9 | 81,1 |
| **SuperGlobal + reranking** | **90,9** | **93,3** | **80,2** | **86,7** |

L'article dépasse l'état de l'art tout en étant des milliers de fois plus rapide.

---

## 2. Implémentation sur Corel-1000

### 2.1 Adaptation : des instances aux catégories

| | Article | Notre travail |
|---|---|---|
| Tâche | instances (même monument) | **catégories** (même classe) |
| Bases | ROxford, RParis (~5 000 images) | Corel-1000 (10 classes × 100) |
| Entraînement | CVNet sur Google Landmarks v2 | ResNet ImageNet + ArcFace + GeM sur 500 images |
| Backbone | ResNet-101 | ResNet-50 (24,6 M paramètres) |
| Réglage de $p$, $p_r$, $p_{ms}$ | sur ROxford 5k | sur l'ensemble d'entraînement Corel |
| Reranking | $M = 400$, $K = 9$, $\beta = 0{,}15$ | $M = 99$ à $200$, $K = 9$, $\beta = 0{,}15$ |
| Pertinence | même monument | même classe que la requête |

> Corel ne demande pas le même objet, mais la même catégorie.

### 2.2 Pipeline complet

![Pipeline SuperGlobal](docs/readme_figures/01_pipeline_superglobal.png)

- **A. Indexation hors ligne** : image à 3 échelles → ResNet → GeM+ / Regional-GeM → whitening 512-d + L2 → Scale-GeM → descripteur global $g$
- **B. Recherche + reranking en ligne** : $\cos(g_q, g_d)$ → top-M → raffinement des candidats → expansion de requête → score final

Tout repose sur des descripteurs globaux, calculés une fois pour toutes.

### 2.3 Backbone, GeM et ArcFace

Image 384 × 256, descripteur final de 512 dimensions. Les poids ImageNet sont chargés depuis `resnet50-11ad3fa6.pth`.

| Étage | Sortie [C, H, W] | Paramètres |
|---|---|---:|
| conv1 | (64, 128, 192) | 9 408 |
| layer1 | (256, 64, 96) | 215 808 |
| layer2 | (512, 32, 48) | 1 219 584 |
| layer3 | (1024, 16, 24) | 7 098 368 |
| layer4 | (2048, 8, 12) | 14 964 736 |
| GeM ($p$ apprenable) | (2048) | 1 |
| Whitening FC ($W$, $b$) | (512) | 1 049 088 |

La perte **ArcFace** (échelle $s = 30$, marge $m = 0{,}2$) est utilisée pendant l'entraînement :
$\mathcal{L} = -\log \dfrac{e^{s\cos(\theta_y+m)}}{e^{s\cos(\theta_y+m)}+\sum_{j\neq y}e^{s\cos\theta_j}}$

### 2.4 Données et protocole

Classes : `beaches`, `bus`, `dinosaurs`, `elephants`, `flowers`, `foods`, `horses`, `monuments`, `mountains_and_snow`, `peolpe_and_villages_in_Africa`.

![Aperçu des classes](docs/readme_figures/03_apercu_classes.jpg)

- 1 000 images 384 × 256 (dont 200 en portrait), base équilibrée.
- Découpage **stratifié** de 500 images d'entraînement et 500 de test (50 par classe), graine 42, sans aucune image commune.
- Chaque image de test sert de requête contre les 499 autres, dont **49 sont pertinentes**.
- Métriques : P@k, R@k, AP, mAP, courbe précision-rappel.
- Tous les paramètres sont réglés **sur l'entraînement uniquement**.

![Répartition train / test](docs/readme_figures/05_split_train_test.png)

![Statistiques de la base](docs/readme_figures/04_stats_base.jpg)

### 2.5 Ce que voit le réseau

Moyenne des 2048 canaux de la carte D (échelle 1), réseau entraîné. Le réseau s'active sur l'objet et beaucoup moins sur le fond ; c'est cette carte que les modules de pooling résument.

![Cartes d'activation](docs/readme_figures/07_cartes_activation.jpg)

![Illustration du pooling GeM / Regional-GeM](docs/readme_figures/08_illustration_pooling.jpg)

### 2.6 Entraînement

ArcFace + GeM, avec un backbone ImageNet affiné doucement : AdamW, lr $10^{-4}$ (backbone) et $10^{-3}$ (têtes), schedule cosinus, batch de 32, images 224, augmentations par recadrage, symétrie et couleurs.

| mAP test à l'époque 15 | Précision de classification | $p$ | Durée |
|---:|---:|---:|---:|
| **97,3 %** | **100 %** | **3,0 → 2,98** (quasi inchangé) | **3 353 s** (15 époques sur CPU) |

![Courbes d'entraînement](docs/readme_figures/06_entrainement.jpg)

Un entraînement court suffit : la mAP de test atteint environ 97 %. Elle n'est suivie qu'à titre indicatif ; aucun choix d'hyper-paramètre ni arrêt anticipé n'en dépend.

### 2.7 Réglage des paramètres

Grille au pas de 1, puis de 0,1, sur l'ensemble d'entraînement, avec un réglage séquentiel $p \to p_r \to p_{ms}$.

![Réglage de p, pr, pms](docs/readme_figures/09_reglage_parametres.jpg)

| Paramètre | Article | Notre valeur |
|---|---|---|
| $p$ (GeM+) | 4,6 | **2,0** ($p$ appris : 2,98) |
| $p_r$ (Regional-GeM) | 2,5 | **3,5** |
| $p_{ms}$ (Scale-GeM) | ∞ (max) | **1,0** (moyenne) |

- Un $p_r$ plus élevé donne plus d'importance aux activations fortes, ce qui exploite mieux les caractéristiques discriminantes.
- $p_{ms} = 1$ conserve l'information des différentes échelles, alors qu'une agrégation trop sélective risque d'en perdre.
- **Attention :** la mAP d'entraînement est saturée (≈ 99,99 %) : **sur des images déjà vues, la grille distingue mal les réglages.**

---

## 3. Résultats et perspectives

Toutes les valeurs sont mesurées sur les **500 requêtes de test**.

### 3.1 Étude d'ablation

Les modules sont ajoutés un par un.

| Méthode | mAP | P@10 | P@20 | R@100 |
|---|---:|---:|---:|---:|
| 0. ResNet ImageNet + GeM ($p=3$), sans entraînement | 89,7 | 94,4 | 93,7 | 95,1 |
| 1. + ArcFace, GeM $p$ appris (1 échelle) | 97,5 | 98,1 | 98,0 | 98,8 |
| 2. + multi-échelle (moyenne) | 97,6 | 98,1 | 98,1 | 98,9 |
| 3. + GeM+ ($p$ réglé) | 97,7 | 98,3 | 98,2 | 99,0 |
| 4. + Regional-GeM | 97,7 | 98,3 | 98,2 | 98,9 |
| 5. + Scale-GeM = SuperGlobal (recherche) | 97,7 | 98,3 | 98,2 | 98,9 |
| 6. + SuperGlobal reranking | **98,0** | 98,2 | 98,2 | 98,9 |

- **ArcFace : +7,8 points**, c'est l'apport majeur.
- **Multi-échelle, GeM+, Regional-GeM, Scale-GeM :** 0,1 point ou moins chacun (images de taille homogène, scènes dominantes).
- **Reranking : +0,3 point.**
- **Bilan : +8,3 points.**

![Ablation mAP](docs/readme_figures/10_ablation_map.jpg)

![Courbes P–R, P@k, R@k](docs/readme_figures/11_courbes_pr_pk_rk.jpg)

![Distribution des AP](docs/readme_figures/12_distribution_ap.png)

> L'entraînement ArcFace fait l'essentiel du gain ; le reranking affine.

### 3.2 Effet du reranking, requête par requête

| Requêtes améliorées | Requêtes dégradées | Requêtes inchangées | Gain moyen |
|---:|---:|---:|---:|
| **183** | **45** | **272** | **+0,30 pt** (IC 95 % : [+0,17 ; +0,45], Wilcoxon $p = 1{,}5\cdot10^{-20}$) |

Le gain est faible mais statistiquement significatif.

![Gain AP par requête](docs/readme_figures/16_reranking_avant_apres.png)

### 3.3 Résultats par classe

AP moyen (%), recherche seule contre recherche + reranking :

| Classe | Recherche | + reranking |
|---|---:|---:|
| beaches | 93,9 | 94,6 |
| bus | 100,0 | 100,0 |
| dinosaurs | 100,0 | 100,0 |
| elephants | 100,0 | 100,0 |
| flowers | 100,0 | 100,0 |
| foods | 99,5 | 99,6 |
| horses | 100,0 | 100,0 |
| monuments | 98,7 | 99,5 |
| mountains_and_snow | 96,8 | 97,6 |
| people_and_villages_in_Africa | 88,0 | 88,6 |

- **Classes parfaites** : bus, dinosaurs, elephants, flowers et horses sont à 100 %.
- Le reranking aide surtout **beaches, monuments et mountains**.
- **Classe difficile** : Africa (88,0 %), confondue avec beaches (5 % du top-10).

![AP par classe](docs/readme_figures/13_ap_par_classe.jpg)

![Confusion des 10 premiers résultats](docs/readme_figures/14_confusion_classes.jpg)

### 3.4 Espace des descripteurs

t-SNE des 500 descripteurs de test à trois stades. Le score de silhouette mesure la séparation des groupes :

| ResNet ImageNet | Après ArcFace | SuperGlobal |
|---:|---:|---:|
| 0,29 | 0,79 | **0,82** |

Plus les classes sont séparées, plus la recherche est facile. Les matrices de similarité deviennent **bloc-diagonales**.

![t-SNE](docs/readme_figures/22_tsne.jpg)

![Matrices de similarité](docs/readme_figures/15_matrices_similarite.jpg)

### 3.5 Exemples de recherche

Un cadre **vert** indique la même classe que la requête, un cadre **rouge** une erreur. La ligne du haut montre la recherche seule, celle du bas la recherche + reranking.

**Requête qui gagne le plus au reranking (n° 386, AP 55 % → 73 %)** : ses voisins sont majoritairement de la bonne classe.

![Plus grand gain](docs/readme_figures/17_exemple_plus_grand_gain.jpg)

**Pire requête (n° 432, AP 12 %)** : tous les voisins partagent la même confusion, et le reranking la renforce.

![Pire requête](docs/readme_figures/18_exemple_pire_requete.jpg)

**Requête aléatoire (n° 44)**

![Requête aléatoire](docs/readme_figures/19_exemple_requete_aleatoire.jpg)

> Le reranking corrige des erreurs, mais la confusion Africa / plages reste.

### 3.6 Sensibilité et coût

Le meilleur réglage est $K = 9$, $\beta = 1$ (98,07 %), et le meilleur $M$ vaut 200 (98,04 %).

![Sensibilité du reranking](docs/readme_figures/20_sensibilite_reranking.jpg)

| Extraction | Recherche | Reranking (top-99) | Mémoire |
|---:|---:|---:|---:|
| **745 ms / image** (3 échelles, CPU, une seule fois, hors ligne) | **0,029 ms / requête** | **1,44 ms / requête** | **1,0 Mo** (512-d, 500 images, ≈ 2 Ko / image) |

![Temps de calcul](docs/readme_figures/21_temps_calcul.png)

> Le reranking coûte à peine plus d'une milliseconde par requête.

### 3.7 Comparaison : protocole Corel classique

Le protocole classique utilise 1 000 requêtes contre les 999 autres images :

| Méthode | mAP | P@10 | R@100 |
|---|---:|---:|---:|
| ResNet ImageNet + GeM | 90,43 | 96,24 | 87,04 |
| SuperGlobal (recherche) | 98,96 | 99,21 | 98,29 |
| **SuperGlobal + reranking** | **99,13** | **99,20** | **98,58** |

*Ce résultat est optimiste, car le modèle a vu 500 de ces images à l'entraînement. La référence du projet reste le test à 500 requêtes.*

**Face à l'article :**
- L'article gagne **+3,7 points** grâce au reranking (ROxford+1M Hard), contre **+0,3 point** ici, car la mAP est déjà à 97,7 % (saturation).
- Les classes sont déjà bien séparées après ArcFace.
- Nous reproduisons l'**efficacité** (1,44 ms) et l'absence de descripteurs locaux.

### 3.8 Limites de l'étude

- **Instances contre catégories** : la méthode est conçue pour retrouver le même monument, alors que Corel demande la même classe, une tâche plus simple.
- **Base minuscule** : 500 images de test, une graine, un seul découpage, donc une variance non négligeable.
- **Entraînement sur 500 images** : risque de sur-apprentissage ; $p$, $p_r$ et $p_{ms}$ sont réglés sur des images déjà vues, ce qui rend le protocole à 1 000 requêtes optimiste.
- **Reproduction partielle** : ResNet-50 au lieu de ResNet-101, sans les poids CVNet de l'article, donc des résultats non comparables directement.
- **Faux voisins** : aucun filtre n'est appliqué aux K voisins du reranking ; s'ils sont de la mauvaise classe, l'erreur est renforcée.

### 3.9 Pistes d'amélioration

- **Backbone** : ResNet-101 ou poids CVNet ; ViT, CLIP ou DINOv2 avec les mêmes modules.
- **Apprentissage de $p$** : geler le backbone puis réapprendre $p$, au lieu de la grille.
- **Validation croisée** : plusieurs découpages et graines, avec des intervalles de confiance sur la mAP.
- **Reranking adaptatif** : $K$ et $\beta$ dépendant de la confiance de la requête.
- **Retour de pertinence** : intégrer le retour de l'utilisateur dans l'expansion de requête.
- **Données** : plus d'images, et une évaluation sur ROxford et RParis, où la méthode est censée briller.

### 3.10 Conclusion

- Méthode reproduite : SuperGlobal, avec un pooling et un reranking entièrement fondés sur des descripteurs globaux.
- Sur Corel-1000, la mAP passe de **89,7 % à 98,0 %** sur 500 requêtes de test (**+8,3 points**).
- ArcFace apporte l'essentiel ; le reranking ajoute +0,3 point.
- Le coût est quasi nul : **1,44 ms** de reranking et **1 Mo** de descripteurs.
- Limites assumées : base petite, catégories et non instances.

---

## 4. Exécution

Le notebook a été conçu pour **Kaggle**. Le GPU est recommandé : l'exécution de référence a tourné sur CPU, avec environ 1 h d'entraînement. Torch, torchvision, scikit-learn, scipy, seaborn, matplotlib, Pillow et tqdm sont déjà disponibles sur Kaggle.

1. Ajouter au notebook la base Corel (un sous-dossier par classe, dans `training_set/` et `test_set/`) et le fichier de poids ImageNet `resnet50-11ad3fa6.pth`.
2. Adapter si besoin `TRAIN_DIR` / `TEST_DIR` (section 2.1) et `WEIGHTS_DIR` (section 2.2).
3. Exécuter toutes les cellules. Les deux dossiers sont fusionnés puis **redécoupés de façon stratifiée en 500 / 500** (graine 42).

Les figures, descripteurs (`.npy`), paramètres (`parametres.json`), tableaux (`.csv`) et le modèle entraîné sont écrits dans `outputs/` (`CFG["OUT_DIR"]`), puis archivés dans `results.zip`.

---

## Fichiers

| Fichier | Rôle |
|---|---|
| `superglobal-cbir.ipynb` | Expérience complète : rappel de la méthode, entraînement, réglage, ablation, analyses, figures |
| `docs/Presentation_SuperGlobal.pdf` | Support de la soutenance |
| `docs/readme_figures/` | Figures produites par le notebook et utilisées dans ce README |

---

## Références

1. S. Shao, K. Chen, A. Karpur, Q. Cui, A. Araujo, B. Cao. *Global Features are All You Need for Image Retrieval and Reranking*, ICCV 2023. [arXiv:2307.13321](https://arxiv.org/abs/2307.13321)
2. F. Radenović, G. Tolias, O. Chum. *Fine-tuning CNN Image Retrieval with No Human Annotation* (GeM), TPAMI 2019.
3. J. Deng, J. Guo, N. Xue, S. Zafeiriou. *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*, CVPR 2019.
4. S. Lee, H. Seong, S. Lee, E. Kim. *Correlation Verification for Image Retrieval* (CVNet), CVPR 2022.
5. J. Z. Wang, J. Li, G. Wiederhold. *SIMPLIcity: Semantics-Sensitive Integrated Matching for Picture Libraries* (base Corel), TPAMI 2001.
