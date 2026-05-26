# **Confidential AI — TEE Logiciel sur GPU Grand Public**



Implémentation d'un Trusted Execution Environment (TEE) logiciel pour l'IA médicale confidentielle sur NVIDIA GTX 1070 — sans infrastructure cloud ni matériel propriétaire.





## 1.Présentation



Ce projet implémente un pipeline complet de Confidential AI permettant de détecter des pneumonies sur des radiographies pulmonaires tout en garantissant la confidentialité des données médicales. Il reproduit les trois propriétés fondamentales d'un TEE matériel (Intel SGX, AMD SEV-SNP) en utilisant uniquement des outils open-source sur GPU grand public.

Propriété TEEImplémentationConfidentialitéAES-256-GCMIntégritéSHA-256IsolationAnaconda + API sécurisée



## 2.Cas d'usage

Les données médicales (radiographies pulmonaires) sont couvertes par le secret médical et le RGPD. Ce projet démontre qu'il est possible de faire tourner un modèle d'IA sur ces données sans jamais les exposer — même à l'administrateur de la machine.



* &#x20;Architecture

┌─────────────────────────────────────────────────────┐

│              MACHINE LOCALE SÉCURISÉE               │

│                                                     │

│  ┌─────────────────┐    ┌──────────────────────┐   │

│  │  Environnement  │    │   NVIDIA GTX 1070    │   │

│  │  Conda          │←──→│   8 Go VRAM          │   │

│  │  PyTorch + API  │    │   ResNet-18 INT4      │   │

│  └─────────────────┘    └──────────────────────┘   │

│                                                     │

│  AES-256-GCM | SHA-256 | FastAPI | dotenv           │

└─────────────────────────────────────────────────────┘

&#x20;        ↑

&#x20;   Requêtes authentifiées uniquement



## 3.Résultats expérimentaux

MétriqueValeurGPUNVIDIA GTX 1070 Max-Q — 8.6 GoModèleResNet-18 (11 177 538 paramètres)DatasetChest X-Ray Pneumonia — 5 856 imagesPrécision test88.5%VRAM utilisée73 MoTaille modèle chiffré44.79 MoInférence SANS TEE3.43 msInférence AVEC TEE5.12 msOverhead TEE49.3%Temps chiffrement AES20.52 msTemps déchiffrement AES20.51 ms



## 4.Structure du projet

tee\_project/

│

├── train\_resnet.py          # Entraînement ResNet-18 + chiffrement AES

├── api\_medicale\_secure.py   # API FastAPI sécurisée

├── metriques.py             # Calcul F1-score, AUC-ROC, matrice confusion

├── keystone\_simulator.py    # Simulation RISC-V Keystone

├── demo\_keystone.py         # Démo comparative Keystone vs GTX 1070

│

├── modele\_medical.bin       # Modèle chiffré AES-256-GCM

├── cle\_medicale.key         # Clé AES (ne jamais partager)

├── meta\_medical.json        # Métadonnées + résultats overhead

├── metriques\_completes.json # F1, AUC-ROC, matrice de confusion

│

├── .env                     # Variables sensibles (ne jamais commiter)

├── .gitignore               # Exclut clé, modèle chiffré, .env

│

└── chest\_xray/              # Dataset (non inclus — voir section Dataset)

&#x20;   ├── train/

&#x20;   │   ├── NORMAL/

&#x20;   │   └── PNEUMONIA/

&#x20;   ├── test/

&#x20;   │   ├── NORMAL/

&#x20;   │   └── PNEUMONIA/

&#x20;   └── val/

&#x20;       ├── NORMAL/

&#x20;       └── PNEUMONIA/



## 5.Installation

Prérequis



Windows 10/11

NVIDIA GPU avec CUDA

Anaconda ou Miniconda



1\. Créer l'environnement

bashconda create -n privacy\_ai\_env python=3.9 -y

conda activate privacy\_ai\_env

conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

pip install cryptography fastapi uvicorn python-multipart passlib pillow requests python-dotenv pyarmor scikit-learn

2\. Télécharger le dataset

Téléchargez le dataset Chest X-Ray Pneumonia sur Kaggle :

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Placez-le dans chest\_xray/ à la racine du projet.

3\. Créer le fichier .env

TEE\_API\_USER=admin

TEE\_API\_PASSWORD=votre\_mot\_de\_passe

TEE\_API\_PORT=8000



* Utilisation

Étape 1 — Entraîner et chiffrer le modèle

bashconda activate privacy\_ai\_env

python train\_resnet.py

Ce script :



Fine-tune ResNet-18 sur le dataset médical

Chiffre le modèle avec AES-256-GCM

Mesure l'overhead TEE

Sauvegarde modele\_medical.bin + cle\_medicale.key



Étape 2 — Lancer l'API sécurisée

bashpython api\_medicale\_secure.py

API disponible sur http://127.0.0.1:8000/docs

Étape 3 — Calculer les métriques complètes

bashpython metriques.py

Étape 4 — Lancer la simulation Keystone

bashpython demo\_keystone.py



## 6.Sécurité

Ce qui est protégé

MenaceProtectionMécanismeVol du disque AES-256-GCMModification du modèle SHA-256Accès non autorisé API HTTP Basic AuthLecture code source PyArmor + dotenv

Limites connues

MenaceStatutSolution futureDump RAM Non protégéMigration NVIDIA H100 CVMVol clé AES Fichier sur disqueTPM / HSM matérielAccès physique machine Non protégéAMD SEV-SNP



## 7.Positionnement vs TEE existants

SolutionScore sécuritéGPUCoûtAccessibilitéAMD SEV-SNP95%Partiel H10030 000€DifficileIntel SGX88%❌CPU spécifiqueMoyenneARM TrustZone80%NPU onlySoC mobileMobile onlyRISC-V Keystone55% Matériel RISC-VAcadémiqueNotre solution50% GTX 1070200€Très facileIA classique17%—Totale



## 8.Perspectives

\#AméliorationGainScore après1PBKDF2 sur la clé AES+15 pts65%2HTTPS / TLS 1.3+8 pts73%3Compilation Nuitka+10 pts73%4Migration H100 + SEV-SNP+30 pts85%5Federated Learning+25 pts88%6Chiffrement Homomorphe FHE+40 pts95%



## 9.Dataset

Chest X-Ray Pneumonia — Kermany et al. (2018)

Guangzhou Women and Children's Medical Center

Disponible sur : https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

EnsembleNORMALPNEUMONIATotalTrain1 3413 8755 216Test234390624Val8816



## 10.Stack technique

Python 3.9          Langage principal

PyTorch 2.x         Framework Deep Learning

torchvision         ResNet-18 + datasets

cryptography        AES-256-GCM

FastAPI             API REST sécurisée

Uvicorn             Serveur ASGI

scikit-learn        Métriques (F1, AUC-ROC)

python-dotenv       Variables d'environnement

PyArmor             Obfuscation code source

Anaconda            Isolation environnement

CUDA 11.8           Accélération GPU



👤 Auteur

Projet académique — Ingénierie de conception en donnees et intelligence artificielle

\[Robert ] — \[ESMT\_DAKAR]

LinkedIn : \[https://www.linkedin.com/in/robert-dakouoing/]



📄 Licence

MIT License — libre d'utilisation pour des fins académiques et de recherche.



"Nous ne sommes pas les premiers à faire de la sécurité pour l'IA. Nous sommes les premiers à la rendre accessible à un hôpital qui n'a pas de datacenter, pas de budget cloud, et pas d'expert en cryptographie — juste un PC avec une vieille carte graphique."



