# Change Log

## Version History

1.3.3 (2026-12-22)

:   -   eoqual-core épinglé sur v0.9.0, pour rester installable avec les
        autres modules EOQual qui en utilisent les nouveautés. Aucun
        changement de code ni de comportement.

1.3.2 (2026-12-19)

:   -   eoqual-core épinglé sur v0.8.0, pour rester installable avec les
        autres modules EOQual qui en utilisent les nouveautés. Aucun
        changement de code ni de comportement.

1.3.1 (2026-12-19)

:   -   eoqual-core épinglé sur v0.7.0, pour rester installable avec les
        autres modules EOQual qui en utilisent les nouveautés. Aucun
        changement de code ni de comportement.

1.3.0 (2026-12-19)

:   -   eoqual-core épinglé sur v0.6.0 (modules rangés en
        sous-paquets) : imports `eoqual.core.fourier.transform`,
        `eoqual.core.estimation.edge` et
        `eoqual.core.image.tiling`. Aucun changement de
        comportement.
    -   Nommage PEP 8 (snake_case, avec exception pour la notation
        physique et mathématique). **Paramètres renommés** :
        `fmeasure(image=...)` (ex-`Image`) et `lpc_si(beta_k=...)`
        (ex-`Beta_k`) ; un appel positionnel est inchangé. Variables et
        fonctions internes renommées, sans changement de résultat.
    -   Référence technique découpée en documents spécialisés dans
        `docs/technique/` (architecture, Full-Reference, No-Reference,
        limites et pistes) ; les chapitres gardent leur numéro.
    -   Documentation réorganisée : documents techniques dans
        `docs/technique/`, publiés avec l'API et les notes de version
        par Sphinx et MyST (`docs/`). Les documents décrivent l'état
        présent ; ce qui change d'une version à l'autre est dans ce
        fichier, et les variantes de méthode écartées sont décrites au
        présent dans les documents.

1.2.4 (2026-11-19)

:   -   **Fix `s3` (Spectral and Spatial Sharpness)** : la mesure
        spectrale et la mesure spatiale par bloc étaient réétalées en
        min-max sur les blocs de l'image **en cours de traitement**,
        rendant le score non comparable entre images et non monotone avec
        le niveau de flou d'une seule image (vérifié : le score
        augmentait sur la majeure partie d'une plage de flou croissant
        testée, au lieu de diminuer). Remplacé par deux transformations
        indépendantes de l'image (`-pente` spectrale, `log1p` de la
        variation totale) — monotone décroissant sur toute la plage
        testée, à l'exception d'un léger résidu entre une image
        parfaitement nette et un flou d'environ 1 pixel (artefact connu
        de contenu proche de Nyquist sur les mesures spectrales, pas
        spécifique à cette correction). **Change les valeurs renvoyées
        par `sharpness(algo="s3")`** par rapport aux versions
        précédentes — voir `REFERENCE_TECHNIQUE.md` §3.3.c et la
        docstring du module pour le détail.
    -   Nouvel exemple `examples/batch_sharpness_assessment.py` :
        évaluation par lot de la netteté d'un répertoire d'images RGB
        TIFF (7 métriques choisies pour leur complémentarité — gradient,
        spectrale, perceptuelle validée par tests subjectifs,
        satellite calibrée), export CSV.
    -   `examples/one_metric_cli.py` : exemple d'usage corrigé
        (`--algo tenengrad` → `tenengrad_otsu`, reliquat du renommage de
        la 1.1.0).

1.2.3 (2026-11-08)

:   -   **Aucun changement de résultat de calcul.** Dépendance
        `eoqual-core` relevée de 0.4.0 à 0.5.0 (purement additive côté
        core : nouveau module `pupil`, rien utilisé ici). Nécessaire
        pour qu'eoqual-deconvolution 0.4.0, qui dépend des deux et passe
        à core 0.5.0, résolve ses dépendances.

1.2.2 (2026-11-02)

:   -   **Aucun changement de résultat de calcul.** Dépendance
        `eoqual-core` relevée de 0.1.0 à 0.4.0 (purement additif côté
        core — `kernel`, `noise`, `psf.integrated_profile`/
        `airy_radius_px`/`supersampled_coverage` — rien utilisé ici ;
        eoqual-metrics ne consomme que `fourier`
        (`dequantize`/`perdecomp`), `edge` et `tiling.tile_bounds`,
        inchangés). Nécessaire pour qu'eoqual-deconvolution (qui dépend
        des deux) résolve ses dépendances — les deux épinglaient des
        tags `eoqual-core` différents, bloquant `poetry lock`. Suite
        complète revérifiée (29 tests, aucune régression).

1.2.1 (2026-10-28)

:   -   **Aucun changement de résultat de calcul** — version purement
        technique/documentaire.
    -   `mse`, `psnr`, `psnrc`, `ncc`, `ndp`, `rmse` : simplifiés à une
        seule implémentation (`numpy`). Les anciennes alternatives
        (`skimage`, `sewar`, `scipy`, `scipy_1`, `scipy_2`, `sklearn`,
        `metrikz`, `image-similarity-measures`) ont été retirées après
        validation — résultat bit-exact ou quasi (écart machine-epsilon)
        et temps de calcul équivalent sur image réelle et synthétique
        (détail dans `formulas.md`). `algo=` reste accepté pour
        compatibilité ascendante : passer une ancienne valeur émet un
        avertissement et le calcul se fait avec `numpy`, sans erreur.
        Exception : l'algo `image-similarity-measures` de `rmse`
        calculait en réalité une métrique différente (RMSE normalisée
        plutôt que brute) — son retrait corrige ce décalage.
    -   `scikit-learn` retiré des dépendances (n'était utilisé que par
        `ndp(algo="sklearn")`, désormais supprimé).
    -   `gmsd`/`issm` : non modifiés, mais la divergence numérique entre
        leurs algos disponibles (`numpy` vs `piq`/`IQA_pytorch` pour
        `gmsd`, `numpy` vs `image-similarity-measures` pour `issm`) est
        désormais documentée avec les écarts mesurés
        (`REFERENCE_TECHNIQUE.md` §2.5) et signalée par un avertissement
        à l'exécution (une fois par process).
    -   Nouveau document `formulas.md` : formule mathématique exacte et
        glossaire de notation commun pour les métriques consolidées en
        une seule implémentation.
    -   `REFERENCE_TECHNIQUE.md` restructuré : la feuille de route (non
        engagée) est déplacée en annexe en fin de document, pour que le
        corps principal reste centré sur l'état actuel.
    -   Nettoyage : commentaires morts/périmés dans `pyproject.toml`, bug
        RST préexistant corrigé (`issm/numpy_impl.py`, substitution
        `|EHS|` mal interprétée).

1.2.0 (2026-10-12)

:   -   **Dynamique des images dans les enveloppes
        image-similarity-measures** : `psnr`, `rmse`, `ssim` reçoivent
        `max_p` = dynamique des images (au lieu des 4095 supposés en
        amont : PSNR de 52 dB au lieu de 28 dB sur une image 0-255),
        `fsim` reçoit des images ramenées sur [0, 255] (T2 = 160) et
        `issm` sur [0, 4095] (formule 12 bits : il renvoyait 0 sur toute
        image 8 bits ou flottante). Résultats désormais indépendants de
        l'échelle des valeurs ; `psnr` et `ssim` égaux aux algos `numpy`
        et `skimage`.
    -   **`issm` réimplémenté** (nouvel algo `numpy`, par défaut) d'après
        Aljanabi et al. (2019) : l'algo `image-similarity-measures`
        renvoyait 0 sur toute image 8 bits ou flottante (conception
        12 bits). Choix documentés là où l'article est muet ou
        incohérent (EHS en comptes pour reproduire ses figures, Canny à
        seuils automatiques façon MATLAB, e = nombre d'Euler) ;
        paramètres `data_range` et `ehs`. 1 pour deux images
        identiques, décroissance avec le bruit, < 0.05 entre images sans
        rapport (`tests/test_issm.py`). L'ancien algo reste disponible
        pour comparaison.
    -   **Correction des enveloppes `image-similarity-measures`**
        (`fsim`, `issm`, `sam`, `sre`, `psnr`, `rmse`, `ssim`, `uqi`) :
        l'axe de canal n'est plus ajouté qu'aux images 2D
        (`core.checker.as_channels_last`). En RVB, `sam` mesurait l'angle
        entre des scalaires (≈ 0 au lieu de 3.49° sur l'image de test),
        `ssim`/`uqi` levaient une erreur et `issm` échouait dans OpenCV ;
        les valeurs sur image 2D sont inchangées.
    -   `sam` : `lower_better: True` (c'est un angle), restreint aux
        images multicanal (`ValueError` sur une image 2D, où il valait
        toujours 0), calcul en float64 (≈ 0.006° au lieu de 0 pour deux
        images identiques en float32). Tests
        `tests/test_ism_wrappers.py` (sautés sans image-similarity-measures).
    -   Échec d'import : `logger.catch(reraise=True)` dans `psi`, `lpc_si`,
        `s3`, et `raise` au lieu de `sys.exit(-2)` dans les backends
        `metrikz`, `ssim_2`, `ssim_4` — la trace reste affichée, mais
        l'`ImportError` d'origine est relancée (rattrapable dans un
        notebook ou un programme appelant ; code retour 1 pour un
        script).
    -   **Rejet des arêtes aberrantes** dans `aem`/`sasbem`
        (`detect_and_measure_edges`) : LSF qui s'annule presque (`|Σ LSF|
        / Σ |LSF| < 0.1`, ligne fine) ou MTF > 1.5 avant Nyquist (lobes
        négatifs). Sur l'image `r0`, `aem` passe de 0.167 à 0.050 (4
        arêtes sur 8 rejetées, dont une à MTF@Nyquist = 73). Seuils
        réglables (`max_mtf_overshoot`, `min_edge_sign_ratio`).
    -   `python >= 3.10` (au lieu de 3.12 : aucune construction du code ne
        l'imposait ; vérifié sous 3.10 et 3.11).
    -   `pyfftw` pris sur PyPI (`>= 0.15.1`, au lieu du dépôt git) :
        wheels avec FFTW embarqué (plus de prérequis système), résultats
        identiques ; installé à partir de Python 3.11 (exigence de
        pyfftw), sous 3.10 seules les métriques
        d'image-similarity-measures sont indisponibles.
    -   `cookiecutter` déplacé des dépendances d'exécution vers le groupe
        `dev`.
    -   Intégration continue des tests (`.github/workflows/tests.yml`).
    -   `license.txt` : titulaire des droits (Olivier Amram) au lieu du
        nom du module.
    -   `sharpness_index` réécrit : calcul en float64 (écart relatif ~6e-5 avec
        l'ancienne version, qui travaillait en float32), suppression d'un
        `print` de débogage et de l'arrêt du processus à l'import
        (`logger.catch` + `sys.exit`) ; nouvelle fonction
        `sharpness_stats` (μ, σ, z, TV, SI) ; `pmode` hors de 0..3 lève
        une `ValueError`. Même nom, même paramètre, même défaut.
    -   Premier test automatisé de l'indice
        (`tests/test_sharpness_index.py`) : moments validés par
        Monte-Carlo, décroissance avec le flou et le bruit.
    -   **Dépendance à eoqual-core** (épinglée sur `v0.1.0`) : la
        décomposition périodique et la déquantification de l'indice SI
        (`eoqual.core.fourier`), le binning de l'ESF, la MTF, la
        MTF@Nyquist, la MTF50 et la FWHM d'`aem`/`sasbem`
        (`eoqual.core.edge`), le découpage en tuiles
        (`eoqual.core.tiling`). Scores `aem`/`sasbem`, MTF@Nyquist, MTF50,
        SI et tuiles inchangés (écarts ≤ 1e-9).
    -   **Correction de la FWHM** d'`aem`/`sasbem` (détails
        `return_details`) : calculée sur la LSF lissée d'un demi-pixel,
        par la première traversée du demi-maximum autour du pic.
        L'ancienne valeur (premier/dernier point au-dessus du seuil sur
        tout le profil, sans interpolation) dépassait 15 px sur un rebond
        de bruit ; les nouvelles valeurs sont cohérentes avec le flou
        simulé (ex. ~2.5 px pour une PSF gaussienne de σ = 1 px).

1.1.0 (2026-09-12)

:   -   **Rupture (sans rétrocompatibilité)** : `sharpness(algo="tenengrad")`
        renommé `"tenengrad_otsu"` (et son seuillage par défaut passe de
        `"max_frac"` à `"otsu"`, sans paramètre arbitraire à régler) ;
        `sharpness(algo="brenner")` renommé `"brenner_vertical"`. Motif :
        ces noms entraient en collision avec `fmeasure(algo="TENG"/"BREN")`,
        qui portent le même nom historique mais implémentent une formule
        différente — les scores n'étaient pas comparables malgré la
        ressemblance de nom. Voir `BIBLIOGRAPHY.md` et la docstring de
        `nr/sharpness/__init__.py`.
    -   Clarification (docs + docstrings) : dans `sharpness` et `fmeasure`,
        `algo=` sélectionne une méthode de mesure différente pour chaque
        valeur — contrairement au reste du registre, où `algo=` sélectionne
        une implémentation alternative d'une même définition. Les valeurs
        ne sont pas interchangeables.
    -   Nouvelle métrique FR `jsd` (distance de Jensen-Shannon entre
        histogrammes d'intensité, nombre de classes adaptatif).
    -   Nouvel algo `sharpness(algo="blur_effect")` (Crété et al. 2007, via
        `skimage.measure.blur_effect`), validé contre
        `deepinv.loss.metric.BlurStrength`.
    -   Fix : normalisation `antonel` (Sx/Sy) alignée sur l'équation du
        papier source (moyenne des ratios, pas ratio des moyennes).
    -   Nouveau document `BIBLIOGRAPHY.md` : référence bibliographique de
        chaque méthode nommée, en un seul endroit — `REFERENCE_TECHNIQUE.md`
        et les docstrings n'en gardent qu'un rappel court.
    -   CI : migration du pipeline de documentation de GitLab CI (jamais
        exécuté, dépôt hébergé sur GitHub) vers GitHub Actions + GitHub
        Pages ; fix de génération autoapi (page "API Reference" vide) ;
        fix d'une source Poetry invalide bloquant `poetry install`.

1.0.0 (2026-09-03)

:   -   Première version publique.
    -   **Full-Reference** (34 métriques) : erreur pixel-à-pixel, signal/bruit
        (SNR, PSNR, WSNR), famille SSIM (SSIM, MS-SSIM, CW-SSIM), corrélation,
        perceptuelle (VIF, FSIM, GMSD, DISTS, LPIPS...), spectrale/télédétection
        (ERGAS, SAM, SRE, RASE).
    -   **No-Reference** : BRISQUE, NIQE, PIQE (statistiques apprises), entropie,
        27 opérateurs de mise au point (`fmeasure`), et une façade `sharpness`
        à 16 algorithmes répartis en 5 familles — gradient, phase, spectral,
        perceptuel, et une famille **satellite** calibrée (MTF, ISO 12233 —
        `aem`/`sasbem`, slanted-edge method sur arêtes naturelles).
    -   **Calcul par tuiles** (opt-in) pour toute métrique No-Reference —
        `eoqual.metrics.compute_score_on_tiles`.
    -   Registre central unique (`config.py::METRICS_CONFIGS`) : chaque métrique
        déclare ses algorithmes, son défaut, son sens d'optimalité. Orchestrateur
        `MetricsRunner` pour le calcul par lot, export console (Rich) et CSV.
    -   Dépendances lourdes (`torch`, `piq`) et optionnelles (`svm`) isolées
        dans des extras `pip install "eoqual-metrics[deep|svm]"` — installation
        de base légère.
    -   Tout algorithme obtenu **par défaut** (sans préciser `algo=`) est sous
        licence permissive — voir `THIRD_PARTY_LICENSES.md` pour le détail
        complet et les quelques algorithmes optionnels qui ne le sont pas.
    -   Documentation : `README.md` (installation, catalogue, licence),
        `REFERENCE_TECHNIQUE.md` (méthode/implémentation/limites par famille),
        `THIRD_PARTY_LICENSES.md` (audit des licences tierces),
        `CONTRIBUTING.md` (signaler un bug, proposer/implémenter une métrique).
        Génération automatique via Sphinx + autoapi (pipeline CI).
