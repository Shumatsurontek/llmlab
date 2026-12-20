# Programme de recherche stratégique : maîtriser les fondations du développement des LLM avant l'extension des restrictions d'accès aux modèles avancés

## 1. CONTEXTE ET OBJECTIF

Anthropic vient d'annoncer une évolution majeure de sa politique d'utilisation de ses modèles Claude les plus avancés.

À partir de son prochain modèle Opus, Anthropic prévoit de bloquer certaines catégories de travaux de recherche et de développement, indépendamment de la taille des modèles concernés :

- LLM pretraining data : constitution, génération, filtrage, déduplication et qualité des corpus d'entraînement.
- Tokenizers : conception, entraînement, optimisation et analyse des tokenizers.
- Model architectures : conception et expérimentation de nouvelles architectures de réseaux de neurones.
- Optimizers : conception, implémentation et optimisation des algorithmes d'entraînement.
- Scaling : lois de mise à l'échelle, scaling laws, compute allocation et extrapolation des performances.

Anthropic précise que les travaux bloqués seront automatiquement redirigés vers un ancien modèle Claude dans ses applications, tandis que les développeurs API pourront choisir d'activer ce mécanisme.

La société indique également que la plupart des travaux de reinforcement learning (RL) et de développement de kernels ne seront pas initialement concernés, tout en laissant entendre que de nouvelles restrictions pourraient apparaître dans les prochaines générations de modèles.

Cette annonce soulève une question fondamentale : sommes-nous en train d'entrer dans une période où l'accès aux capacités de recherche avancée en IA pourrait progressivement devenir limité, notamment pour les chercheurs indépendants, les ingénieurs et les petites équipes ?

Je souhaite mener une recherche approfondie sur ces sujets avant que d'éventuelles restrictions supplémentaires ne rendent certaines expérimentations plus difficiles.

**L'objectif est de développer une maîtrise technique et théorique suffisamment solide pour pouvoir concevoir, implémenter, entraîner, optimiser et analyser des modèles de langage de manière autonome, sans dépendre exclusivement des modèles propriétaires et des outils d'assistance les plus récents.**

Il ne s'agit pas de rechercher des moyens de contourner des mécanismes de sécurité, mais de comprendre les fondations scientifiques et techniques de la discipline et de construire une capacité de recherche indépendante.

---

## 2. AXE I — LLM PRETRAINING : MAÎTRISER L'ENTRAÎNEMENT DES MODÈLES

Étudier en profondeur l'ensemble du processus de préentraînement d'un LLM moderne.

### Questions de recherche

- Comment construire un dataset de préentraînement de haute qualité à partir de sources hétérogènes ?
- Comment évaluer la qualité, la diversité et la distribution d'un corpus ?
- Quelles sont les méthodes modernes de déduplication exacte et approximative ?
- Comment détecter et éliminer les données contaminées, synthétiques ou de faible qualité ?
- Comment mesurer la contamination entre les données d'entraînement et les benchmarks ?
- Comment gérer les données multilingues, le code, les mathématiques et les documents structurés ?
- Quelle est l'influence de la qualité des données sur les performances finales ?
- Comment déterminer le nombre optimal de tokens d'entraînement pour un budget compute donné ?

### Sujets techniques à approfondir

- Data mixture optimization.
- MinHash et locality-sensitive hashing.
- Deduplication à grande échelle.
- Data filtering et quality scoring.
- Curriculum learning.
- Synthetic data generation.
- Domain-specific pretraining.
- Chinchilla scaling laws.
- Data contamination analysis.
- Dataset provenance et documentation.

### Expériences à réaliser

Construire un pipeline complet de préparation d'un corpus permettant de :
1. Collecter plusieurs sources de données ouvertes.
2. Nettoyer et normaliser les documents.
3. Dédupliquer les données.
4. Évaluer automatiquement leur qualité.
5. Construire plusieurs distributions de données.
6. Mesurer l'influence de chaque distribution sur un modèle entraîné.

Livrable : un pipeline reproductible de préparation de données de préentraînement avec métriques, benchmarks et documentation.

---

## 3. AXE II — TOKENIZERS : COMPRENDRE ET CONCEVOIR LA TOKENISATION

Étudier les tokenizers modernes comme une composante fondamentale des architectures LLM.

### Questions de recherche

- Comment fonctionne réellement BPE ?
- Quelles différences entre BPE, WordPiece, Unigram et SentencePiece ?
- Comment construire un tokenizer à partir de zéro ?
- Comment optimiser le vocabulaire pour plusieurs langues ?
- Quel impact la tokenisation a-t-elle sur les performances d'un modèle ?
- Comment la tokenisation affecte-t-elle le coût d'inférence et d'entraînement ?
- Comment les tokenizers traitent-ils le code, les nombres, les symboles et les données mathématiques ?
- Quels sont les compromis entre taille du vocabulaire, longueur des séquences et complexité des embeddings ?

### Sujets techniques

- Byte Pair Encoding.
- SentencePiece.
- Unigram Language Model.
- Byte-level tokenization.
- Vocabulary optimization.
- Fertility metrics.
- Token efficiency.
- Multilingual tokenization.
- Special tokens.
- Tokenizer-model co-design.

### Expériences

Implémenter plusieurs tokenizers et comparer leurs performances sur :
- Un corpus français et anglais.
- Du code Python, C++ et Rust.
- Des expressions mathématiques.
- Des données structurées JSON.
- Des corpus multilingues.

Mesurer le nombre de tokens par document, la compression, la vitesse, la robustesse et l'impact sur l'entraînement.

Livrable : un benchmark comparatif et un tokenizer entraîné de manière autonome.

---

## 4. AXE III — MODEL ARCHITECTURES : ALLER AU-DELÀ DU TRANSFORMER CLASSIQUE

Étudier les architectures modernes et les pistes de recherche susceptibles de remplacer ou d'améliorer les Transformers.

### Architectures à analyser

- Vanilla Transformer.
- Decoder-only Transformer.
- Encoder-decoder architectures.
- Pre-LayerNorm et Post-LayerNorm.
- Rotary Positional Embeddings (RoPE).
- ALiBi.
- Multi-Head Attention.
- Multi-Query Attention.
- Grouped-Query Attention.
- Multi-Head Latent Attention.
- Sliding Window Attention.
- Sparse Attention.
- FlashAttention.
- Mixture of Experts (MoE).
- Switch Transformers.
- DeepSeekMoE.
- Mamba et State Space Models.
- Hybrid Transformer-SSM.
- RetNet.
- Linear Attention.
- Recurrent architectures.

### Questions de recherche

- Quelles sont les limites fondamentales du Transformer ?
- Comment réduire la complexité quadratique de l'attention ?
- Comment améliorer le rapport qualité/compute ?
- Comment concevoir des architectures capables de traiter des contextes très longs ?
- Quels sont les avantages et inconvénients des architectures récurrentes ?
- Pourquoi les architectures MoE permettent-elles d'augmenter le nombre de paramètres sans augmenter proportionnellement le compute actif ?
- Quels sont les compromis entre mémoire, latence, débit et qualité ?

### Expériences

Implémenter plusieurs architectures à petite échelle avec PyTorch.

Comparer :
- Nombre de paramètres.
- FLOPs.
- Memory footprint.
- Training throughput.
- Inference latency.
- Perplexity.
- Scaling behavior.

Livrable : une bibliothèque expérimentale de petites architectures LLM avec benchmarks reproductibles.

---

## 5. AXE IV — OPTIMIZERS : COMPRENDRE LES MÉCANISMES D'APPRENTISSAGE

Étudier les algorithmes d'optimisation utilisés pour entraîner les modèles de langage modernes.

### Algorithmes fondamentaux

- SGD.
- Momentum.
- RMSProp.
- Adam.
- AdamW.
- Adafactor.
- Lion.
- Sophia.
- Muon.
- Shampoo.
- LAMB.
- 8-bit optimizers.

### Questions de recherche

- Pourquoi AdamW est-il devenu un standard ?
- Quels sont les effets de weight decay, warmup et learning rate scheduling ?
- Comment optimiser les hyperparamètres ?
- Pourquoi certains optimiseurs sont-ils plus efficaces à grande échelle ?
- Comment réduire la mémoire consommée par les états de l'optimiseur ?
- Quels sont les compromis entre stabilité, convergence et généralisation ?
- Comment adapter un optimiseur à une architecture particulière ?

### Expériences

Entraîner le même modèle avec plusieurs optimiseurs, à budget compute comparable.

Mesurer :
- Convergence.
- Loss curves.
- Gradient norms.
- Stability.
- Memory consumption.
- Training throughput.
- Final perplexity.

Livrable : un benchmark d'optimiseurs avec implémentations PyTorch et analyse scientifique.

---

## 6. AXE V — SCALING LAWS : COMPRENDRE LES LIMITES DE LA MISE À L'ÉCHELLE

Étudier les lois empiriques et théoriques qui déterminent les performances des modèles en fonction de leurs ressources.

### Sujets fondamentaux

- Kaplan scaling laws.
- Chinchilla scaling laws.
- Compute-optimal training.
- Model size scaling.
- Dataset size scaling.
- Training duration.
- Inference-time scaling.
- Test-time compute.
- Neural scaling behavior.
- Emergent capabilities.
- Data versus parameters trade-offs.
- Compute allocation.

### Questions de recherche

- Comment prédire la loss d'un modèle à partir de petits modèles ?
- Comment déterminer le nombre optimal de paramètres pour un budget compute ?
- Comment extrapoler les résultats d'un entraînement de 100 millions de paramètres vers plusieurs milliards ?
- Existe-t-il des changements de régime dans les scaling laws ?
- Comment distinguer les véritables capacités émergentes des effets de métriques ?
- Quel est l'impact de la qualité des données sur les lois de scaling ?
- Comment arbitrer entre davantage de paramètres, davantage de données et davantage de compute ?

### Expériences

Créer une famille de modèles de différentes tailles et entraîner chaque modèle avec plusieurs budgets de tokens.

Construire des courbes de scaling et ajuster des modèles mathématiques permettant de prédire les performances.

Livrable : une étude empirique de scaling laws avec code, données et résultats reproductibles.

---

## 7. AXE VI — REINFORCEMENT LEARNING ET POST-TRAINING

Même si Anthropic indique que la majorité des travaux RL ne seront pas initialement bloqués, il est important de comprendre cette discipline en profondeur.

### Sujets à étudier

- RLHF.
- PPO.
- DPO.
- IPO.
- KTO.
- GRPO.
- RLAIF.
- Reward modeling.
- Process Reward Models.
- Outcome Reward Models.
- Constitutional AI.
- Rejection sampling.
- Best-of-N sampling.
- On-policy et off-policy learning.
- Verifiable rewards.
- Tool-use reinforcement learning.
- Agentic training.

### Questions de recherche

- Comment entraîner un modèle à partir de préférences humaines ?
- Comment construire un reward model fiable ?
- Quels sont les problèmes de reward hacking ?
- Comment stabiliser PPO et GRPO ?
- Dans quelles conditions DPO peut-il remplacer PPO ?
- Comment entraîner des modèles capables de résoudre des problèmes de raisonnement ?
- Comment mesurer les gains réels du post-training ?

### Expériences

Construire un environnement de recherche simplifié permettant d'entraîner un petit modèle sur des tâches vérifiables.

Comparer plusieurs approches de post-training sur les mêmes données et budgets.

Livrable : un pipeline de post-training et un benchmark comparatif.

---

## 8. AXE VII — GPU KERNELS ET ML SYSTEMS

Les kernels sont un domaine particulièrement stratégique : ils se trouvent à l'intersection entre mathématiques, architecture matérielle et performance des modèles.

### Sujets techniques

- CUDA programming.
- Triton.
- PyTorch custom operators.
- FlashAttention.
- Fused kernels.
- GEMM optimization.
- Matrix multiplication.
- Memory coalescing.
- Shared memory.
- Register pressure.
- Occupancy.
- Warp scheduling.
- Tensor Cores.
- Quantization kernels.
- KV cache optimization.
- PagedAttention.
- Distributed training.
- Tensor parallelism.
- Pipeline parallelism.
- Expert parallelism.
- Sequence parallelism.

### Questions de recherche

- Comment optimiser un kernel de multiplication matricielle ?
- Pourquoi les accès mémoire déterminent-ils souvent les performances ?
- Comment concevoir des kernels fused ?
- Comment optimiser FlashAttention ?
- Comment améliorer le throughput des modèles MoE ?
- Comment optimiser le rapport FLOPs/bande passante mémoire ?
- Comment concevoir un moteur d'inférence performant ?

### Expériences

Implémenter et benchmarker plusieurs kernels Triton.

Comparer les résultats avec les implémentations PyTorch et les kernels de référence.

Livrable : un repository de kernels optimisés avec benchmarks et analyses hardware.

---

## 9. AXE VIII — RECHERCHE INDÉPENDANTE ET MODÈLES OPEN WEIGHT

Identifier les modèles, frameworks, datasets et infrastructures qui permettent de poursuivre des travaux de recherche indépendamment des modèles propriétaires.

Analyser notamment :

- PyTorch.
- Hugging Face Transformers.
- Hugging Face Tokenizers.
- Hugging Face TRL.
- LitGPT.
- nanoGPT.
- torchtitan.
- Megatron-LM.
- DeepSpeed.
- Axolotl.
- Unsloth.
- vLLM.
- SGLang.
- llama.cpp.
- MLX.
- JAX.
- MaxText.
- NVIDIA NeMo.

Identifier les modèles open-weight pertinents pour la recherche, leurs licences, leurs architectures, leurs exigences matérielles et leurs possibilités de modification.

Distinguer soigneusement :
- Open source.
- Open weights.
- Open training code.
- Open datasets.
- Reproducible research.

Je souhaite comprendre quels composants peuvent réellement être reconstruits et entraînés indépendamment.

---

## 10. AXE IX — CARTOGRAPHIE DES RESTRICTIONS ET DE LEURS CONSÉQUENCES

Analyser en profondeur l'annonce d'Anthropic et ses implications.

### Questions à examiner

1. Quels types de prompts et de travaux seront concrètement bloqués ?
2. Comment le système détecte-t-il les catégories de recherche concernées ?
3. Quelles différences entre le comportement des applications Claude et celui de l'API ?
4. Que signifie exactement le fallback vers un modèle précédent ?
5. Les restrictions concernent-elles uniquement les modèles Opus ou pourraient-elles s'étendre à Sonnet et Haiku ?
6. Pourquoi les restrictions sont-elles appliquées indépendamment de la taille des modèles ?
7. Quelles sont les justifications scientifiques et sécuritaires de ces restrictions ?
8. Quels travaux de recherche sont susceptibles d'être concernés à moyen terme ?
9. Quel impact sur les chercheurs universitaires, les startups et les laboratoires indépendants ?
10. Comment les autres grands laboratoires pourraient-ils adopter des politiques similaires ?

Analyser également les positions et politiques d'OpenAI, Google DeepMind, Meta, Mistral AI et des principaux laboratoires de recherche.

Ne pas spéculer sans preuve : distinguer systématiquement les faits confirmés, les interprétations et les scénarios prospectifs.

---

## 11. MÉTHODOLOGIE DE RECHERCHE

Je veux une recherche scientifique, technique et documentée, pas une simple synthèse vulgarisée.

Privilégier :

- Articles scientifiques originaux.
- Papers arXiv.
- Publications NeurIPS, ICML, ICLR, MLSys et ACL.
- Documentation officielle.
- Repositories GitHub.
- Implémentations de référence.
- Benchmarks reproductibles.
- Analyses techniques de chercheurs reconnus.
- Retours d'expérience de personnes ayant entraîné des modèles à grande échelle.

Pour chaque sujet :

1. Expliquer les fondements mathématiques.
2. Identifier les papiers fondateurs.
3. Présenter les avancées récentes.
4. Comparer les approches concurrentes.
5. Identifier les limites connues.
6. Proposer des expériences concrètes.
7. Fournir des implémentations de référence.
8. Définir des métriques d'évaluation.
9. Identifier les compétences nécessaires.
10. Évaluer les ressources matérielles et financières requises.

Chaque affirmation technique importante doit être accompagnée d'une source vérifiable, idéalement avec DOI, arXiv ID ou repository GitHub.

Privilégier les publications 2023–2026 pour les avancées récentes, sans négliger les travaux fondateurs.

---

## 12. CONSTRUCTION D'UN PROGRAMME DE RECHERCHE PERSONNEL

À partir de cette analyse, construire un programme d'apprentissage et d'expérimentation sur 6 à 12 mois.

Le programme doit être organisé en trois niveaux :

### Niveau 1 — Fondations
Comprendre mathématiquement et techniquement les mécanismes fondamentaux :
- Transformers.
- Tokenizers.
- Optimizers.
- Pretraining.
- Scaling laws.

### Niveau 2 — Implémentation
Être capable de reconstruire les composants :
- Tokenizer from scratch.
- Transformer from scratch.
- Training loop.
- Optimizers.
- Dataset pipeline.
- Distributed training.
- Evaluation harness.

### Niveau 3 — Recherche originale
Développer une capacité à formuler et tester des hypothèses scientifiques :
- Nouvelles architectures.
- Optimisation des données.
- Efficacité des entraînements.
- Alternative optimizers.
- Scaling experiments.
- Kernel optimization.
- RL et post-training.

Pour chaque semaine, préciser :
- Les objectifs scientifiques.
- Les concepts mathématiques à maîtriser.
- Les papers à lire.
- Les repositories à étudier.
- Les exercices de programmation.
- Les expériences à réaliser.
- Les résultats attendus.
- Les livrables GitHub.

---

## 13. CONTRAINTES MATÉRIELLES ET ENVIRONNEMENT DE RECHERCHE

Construire les propositions autour de ressources réalistes, en distinguant :

1. Recherche réalisable sur un MacBook Pro M5 Pro avec 48 Go de RAM.
2. Expérimentations sur une seule GPU grand public.
3. Expérimentations sur plusieurs GPU.
4. Entraînements nécessitant une infrastructure cloud.

Préciser systématiquement :
- Nombre de paramètres.
- Nombre de tokens.
- Mémoire nécessaire.
- Temps estimé.
- Budget estimatif.
- Compute requis.
- Limites expérimentales.

Ne pas confondre la capacité à démontrer un mécanisme à petite échelle et la capacité à reproduire les performances d'un modèle frontier.

---

## 14. LIVRABLE FINAL ATTENDU

Je souhaite obtenir un véritable rapport de recherche structuré, organisé comme un programme de R&D indépendant.

Il doit contenir :

1. Executive summary sur les restrictions Anthropic.
2. Analyse détaillée des domaines concernés.
3. Cartographie des risques d'évolution des restrictions.
4. État de l'art scientifique par domaine.
5. Liste priorisée des 50 à 100 papers les plus importants.
6. Liste des 30 repositories GitHub à étudier ou reproduire.
7. Comparaison des frameworks et outils disponibles.
8. Roadmap technique de 6 à 12 mois.
9. Projets pratiques classés par difficulté.
10. Budget et infrastructure nécessaires.
11. Liste des compétences à acquérir en priorité.
12. Identification de pistes de recherche originales encore insuffisamment explorées.

### EXIGENCE FINALE

Je ne cherche pas à simplement apprendre à utiliser les LLM.

Je veux comprendre ce qui se passe sous le capot, depuis les données brutes jusqu'au modèle entraîné, depuis les opérations mathématiques jusqu'aux kernels GPU, depuis l'optimisation des gradients jusqu'aux lois de scaling.

Je veux être capable de lire un paper récent, comprendre les mathématiques, reconstruire l'implémentation, reproduire les résultats et proposer mes propres améliorations.

**Considère ce travail comme la construction d'un laboratoire personnel de recherche en Large Language Models, avec pour objectif de développer une véritable indépendance scientifique et technique avant que l'accès aux outils de recherche avancés ne soit davantage restreint.**

Ne te contente pas d'une réponse généraliste. Approfondis chaque axe, confronte les sources, identifie les controverses et transforme les connaissances en expériences reproductibles.