# 🎯 PROJECT ROADMAP - Brain Tumor Detection CNN in C++

## 📋 OVERVIEW

Ce projet implémente un **CNN (Convolutional Neural Network) complet** pour la détection de tumeurs cérébrales à partir d'images IRM. Le projet est structuré en missions progressives, chacune construisant sur la précédente.

**Statut global**: 
- ✅ Mission 1: COMPLÉTÉE (100%)
- 🔄 Mission 2: EN COURS (Tensor ✅ + Couches À FAIRE)
- 🔜 Mission 3: PLANIFIÉE

---

## 🎯 MISSIONS PRINCIPALES

### ✅ **MISSION 1** - Configuration du projet (COMPLÉTÉE)

**Objectif**: Configurer la structure du projet, créer tous les fichiers, et vérifier la compilation

**Réalisé**:
- ✅ 46 fichiers créés (22 headers + 18 implémentations + 3 apps + tests)
- ✅ Configuration CMake complète
- ✅ Compilation 100% successful
- ✅ Tests 5/5 PASS
- ✅ Zéro dépendance externe

**Status**: ✅ **VALIDÉE**

---

### 🔄 **MISSION 2** - Implémentation des fonctionnalités (EN COURS)

#### **PHASE 1: TENSOR OPERATIONS** ✅ COMPLÉTÉE

**16 opérations implémentées**:

| Catégorie | Opérations | Status |
|-----------|-----------|--------|
| **Initialisation** | `fill()`, `fillRandom()` | ✅ |
| **Reshaping** | `reshape()`, `transpose()` | ✅ |
| **Élément-par-élément** | `add()`, `subtract()`, `multiply()`, `scalarMultiply()` | ✅ |
| **In-place** | `addInPlace()`, `scalarMultiplyInPlace()` | ✅ |
| **Matrice** | `matmul()` (multiplication matricielle) | ✅ |
| **Réductions** | `sum()`, `mean()`, `max()`, `min()` | ✅ |
| **Utilitaires** | `clone()`, `isShapeCompatible()` | ✅ |

**Tests**: ✅ **10/10 PASS**

**Fichiers modifiés**:
- `include/tensor/tensor.hpp` - +170 lignes
- `src/tensor/tensor.cpp` - +370 lignes
- `tests/test_tensor.cpp` - 10 tests complets

---

#### **PHASE 2: NEURAL NETWORK LAYERS** (57% Complete - 4/7 Implemented)

✅ **4 Couches Implémentées**:

##### ✅ 2.1. **ReLU Layer** 
```
Priorité: 🔴 HAUTE
Complexité: ⭐ (Simple)
Fichiers: include/nn/relu.hpp, src/nn/relu.cpp
Status: ✅ COMPLETE & TESTED

Forward:  output = max(0, input)
Backward: grad_input = grad_output * (input > 0)

Implémentation:
✓ Stockage du mask pour backward
✓ Support toutes formes de tenseur
✓ Efficace en mémoire (vector<float>)
```

##### ✅ 2.2. **Linear (Dense) Layer**
```
Priorité: 🔴 HAUTE
Complexité: ⭐⭐ (Modéré)
Fichiers: include/nn/linear.hpp, src/nn/linear.cpp
Status: ✅ COMPLETE & TESTED

Membres: weights (outFeatures x inFeatures), bias (outFeatures)
Forward:  output = matmul(input, weights.T) + bias
Backward: Calcul complet des gradients

Implémentation:
✓ He initialization des poids
✓ Calcul gradient weights: gradW = gradOutput^T @ input
✓ Calcul gradient bias: gradB = sum(gradOutput, axis=0)
✓ Support batch processing
```

##### ✅ 2.3. **Softmax Layer**
```
Priorité: 🔴 HAUTE
Complexité: ⭐⭐ (Modéré)
Fichiers: include/nn/softmax.hpp, src/nn/softmax.cpp
Status: ✅ COMPLETE & TESTED

Forward:  output = exp(x - max) / sum(exp(...))  // Stable numeriquement
Backward: Jacobian-based backprop

Implémentation:
✓ Stabilité numérique (soustrait max avant exp)
✓ Support 1D (single sample) et 2D (batch)
✓ Normalisation efficace par ligne
✓ Stockage output pour backward
```

##### ✅ 2.4. **Flatten Layer**
```
Priorité: 🟡 MOYENNE
Complexité: ⭐ (Trivial)
Fichiers: include/nn/flatten.hpp, src/nn/flatten.cpp
Status: ✅ COMPLETE & TESTED

Forward:  reshape(input, [total_size])
Backward: reshape(grad, original_shape)

Implémentation:
✓ Stockage forme originale pour backward
✓ Zero-copy reshape (seulement mémoire)
✓ Pont entre couches Conv2D et Linear
```

---

⏳ **3 Couches Restantes**:

##### ⏳ 2.5. **Conv2D Layer** ⭐⭐⭐
```
Priorité: 🔴 CRITIQUE
Complexité: ⭐⭐⭐ (Très complexe)
Fichiers: include/nn/conv2d.hpp, src/nn/conv2d.cpp
Status: ⏳ TODO

Membres: kernel (outChannels x inChannels x kernelSize x kernelSize)
Forward:  Convolution 2D avec stride
Backward: Conv2D backward pass complet

Pourquoi: CŒUR du CNN - opération principale
Estimation: 4-6 heures
```

##### ⏳ 2.6. **MaxPool2D Layer**
```
Priorité: 🟡 MOYENNE
Complexité: ⭐⭐ (Modéré)
Fichiers: include/nn/maxpool2d.hpp, src/nn/maxpool2d.cpp
Status: ⏳ TODO

Forward:  Max pooling avec poolSize et stride
Backward: Gradient au pixel max uniquement

Pourquoi: Réduction de dimension + feature extraction
Estimation: 1-2 heures
```

##### ⏳ 2.7. **Sequential Model**
```
Priorité: 🟡 MOYENNE
Complexité: ⭐⭐ (Modéré)
Fichiers: include/nn/sequential.hpp, src/nn/sequential.cpp
Status: ⏳ TODO

Méthodes:
- addLayer(layer): Ajouter une couche
- forward(input): Passer à travers toutes les couches
- backward(grad): Backprop à travers toutes les couches

Pourquoi: Conteneur principal pour le modèle complet
Estimation: 1-2 heures
```

---

#### **PHASE 3: LOSS FUNCTIONS** (À FAIRE)

##### 3.1. **Cross-Entropy Loss**
```
Priorité: 🔴 CRITIQUE
Complexité: ⭐⭐ (Modéré)
Fichiers: include/loss/cross_entropy.hpp, src/loss/cross_entropy.cpp

Forward:  loss = -sum(targets * log(predictions))
Backward: grad = (predictions - targets) / batch_size

Pourquoi: Loss function standard pour classification multi-classe
```

---

#### **PHASE 4: OPTIMIZER** (À FAIRE)

##### 4.1. **SGD Optimizer**
```
Priorité: 🔴 CRITIQUE
Complexité: ⭐⭐ (Modéré)
Fichiers: include/optim/sgd.hpp, src/optim/sgd.cpp

Méthodes:
- Constructor: SGD(learning_rate, momentum=0)
- step(parameters, gradients): parameters -= lr * gradients

Pourquoi: Algorithm d'optimisation pour l'entraînement
```

---

#### **PHASE 5: TRAINING LOOP** (À FAIRE)

##### 5.1. **Trainer Class**
```
Priorité: 🔴 CRITIQUE
Complexité: ⭐⭐⭐ (Complexe)
Fichiers: include/training/trainer.hpp, src/training/trainer.cpp

Méthodes:
- train(epochs, batchSize):
  * Pour chaque epoch:
    - Pour chaque batch:
      * forward pass
      * compute loss
      * backward pass
      * optimize
    - Log metrics
- evaluate(dataset): Évaluer sur dataset

Pourquoi: Cœur de l'entraînement du modèle
```

##### 5.2. **Metrics**
```
Priorité: 🟡 MOYENNE
Complexité: ⭐⭐ (Modéré)
Fichiers: include/training/metrics.hpp, src/training/metrics.cpp

Méthodes:
- accuracy(predictions, targets)
- precision(predictions, targets)
- recall(predictions, targets)
- f1_score(predictions, targets)

Pourquoi: Évaluation de la performance du modèle
```

---

#### **PHASE 6: DATA HANDLING** (À FAIRE)

##### 6.1. **Dataset**
```
Priorité: 🔴 HAUTE
Complexité: ⭐⭐⭐ (Complexe)
Fichiers: include/data/dataset.hpp, src/data/dataset.cpp

Méthodes:
- loadDataset(path): Charger toutes les images
- getBatch(batchSize, index): Retourner un batch
- getSize(): Nombre total d'images
- getSplit(ratio): Train/Val/Test split

Pourquoi: Interface principale pour les données
```

##### 6.2. **ImageLoader**
```
Priorité: 🟡 MOYENNE
Complexité: ⭐⭐ (Modéré)
Fichiers: include/data/image_loader.hpp, src/data/image_loader.cpp

Méthodes:
- loadImage(path): Charger une image → Tensor
- Pour commencer: Format synthétique ou PNG simple

Pourquoi: Charger les données d'entrée
```

##### 6.3. **ImagePreprocessor**
```
Priorité: 🟡 MOYENNE
Complexité: ⭐⭐ (Modéré)
Fichiers: include/data/image_preprocessor.hpp, src/data/image_preprocessor.cpp

Méthodes:
- normalize(image): Normaliser pixels à [0,1] ou [-1,1]
- resize(image, height, width): Redimensionner
- augment(image): Data augmentation (optionnel)

Pourquoi: Préparer les données pour le réseau
```

---

#### **PHASE 7: APPLICATIONS** (À FAIRE)

##### 7.1. **train.cpp** (Priorité: CRITIQUE)
```
Étapes:
1. Charger/Créer le dataset
2. Créer le modèle Sequential avec couches
3. Instancier l'optimizer et loss
4. Créer le trainer
5. Lancer train(epochs, batchSize)
6. Sauvegarder le modèle (optionnel)
```

##### 7.2. **evaluate.cpp** (Priorité: MOYENNE)
```
Étapes:
1. Charger le modèle sauvegardé
2. Charger dataset de validation
3. Évaluer les metrics
4. Afficher les résultats
```

##### 7.3. **predict.cpp** (Priorité: MOYENNE)
```
Étapes:
1. Prendre chemin d'image en argument
2. Charger le modèle
3. Charger et prétraiter l'image
4. Faire une prédiction
5. Afficher classe prédite + confiance
```

---

### 📅 **MISSION 3** - Optimizations et Features Avancées (FUTURE)
- GPU acceleration avec CUDA
- Model serialization/deserialization
- Multi-threaded training
- Batch normalization
- Dropout
- Advanced optimizers (Adam, RMSprop)

---

## 📊 CHRONOLOGIE RECOMMANDÉE

```
1️⃣  ReLU Layer (Simple, Essential) ........................... ✅ DONE
2️⃣  Linear Layer (Critical pour classification) .............. ✅ DONE
3️⃣  Softmax Layer (Normalisation probabilités) ............... ✅ DONE
4️⃣  Flatten Layer (Transition simple) ........................ ✅ DONE
5️⃣  Conv2D Layer (Complexe, CŒUR) ........................... ⏳ NEXT
6️⃣  MaxPool2D Layer (Réduction) ............................. ⏳ TODO
7️⃣  Sequential Model (Conteneur) ............................ ⏳ TODO
8️⃣  Cross-Entropy Loss (Loss function) ....................... ⏳ TODO
9️⃣  SGD Optimizer (Optimisation) ............................ ⏳ TODO
🔟 Trainer Class (Training loop) ........................... ⏳ TODO
1️⃣1️⃣ Metrics (Évaluation) .................................... ⏳ TODO
1️⃣2️⃣ Dataset (Données) ...................................... ⏳ TODO
1️⃣3️⃣ ImageLoader (Chargement) ................................ ⏳ TODO
1️⃣4️⃣ ImagePreprocessor (Prétraitement) ....................... ⏳ TODO
1️⃣5️⃣ train.cpp (App main) .................................. ⏳ TODO
1️⃣6️⃣ evaluate.cpp (Évaluation) .............................. ⏳ TODO
1️⃣7️⃣ predict.cpp (Prédiction) ............................... ⏳ TODO
```

---

## 📈 PROGRESSION GLOBALE

| Mission | Phase | Statut | Complétude |
|---------|-------|--------|-----------|
| Mission 1 | Setup | ✅ DONE | 100% |
| Mission 2 | Tensor | ✅ DONE | 100% |
| Mission 2 | Layers (7) | 🔄 IN PROGRESS | 57% (4/7) |
| Mission 2 | Loss | 🔄 TODO | 0% |
| Mission 2 | Optimizer | 🔄 TODO | 0% |
| Mission 2 | Training | 🔄 TODO | 0% |
| Mission 2 | Data (3) | 🔄 TODO | 0% |
| Mission 2 | Apps (3) | 🔄 TODO | 0% |
| Mission 3 | Advanced | 🔜 FUTURE | 0% |

**Complétude Mission 2**: ~28% (Tensor ✅ + 4/7 Layers ✅)
**Complétude globale**: ~14%

### Détails Couches Implémentées:
- ✅ ReLU - Forward/Backward complets
- ✅ Linear - He init + gradient computation
- ✅ Softmax - Numériquement stable
- ✅ Flatten - Zero-copy reshape

### Prochaine Étape:
- 🔴 Conv2D (CRITICAL - 4-6 heures)

---

## 🔧 COMMANDES DE BUILD

```bash
# Configuration Release
cd /home/vahatra/Documents/L3-MIT-2025-2026/ANALYSE/projet/analysis-project
rm -rf build && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release

# Compilation
make -j$(nproc)

# Tests
make test

# Run individual test
./bin/test_tensor

# Clean
make clean
```

---

## 📝 POINTS IMPORTANTS

### Validation Numérique
- Vérifier chaque opération avec des calculs manuels
- Tester les dimensions des tenseurs
- Valider les gradients

### Memory Safety
- Attention aux dimensions incompatibles
- Vérifier les allocations
- Éviter les fuites mémoire

### Tests Unitaires
- Écrire des tests pour chaque nouvelle couche
- Tester forward ET backward
- Valider avec des cas simples d'abord

### Compilation
- Toujours compiler en Release pour perf
- Warnings à zéro
- C++20 strict

---

## 🎓 STRUCTURE D'UNE COUCHE

Chaque couche suit ce pattern:

```cpp
// Header: include/nn/layer_name.hpp
class LayerName : public Layer {
public:
    LayerName(/* params */);
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    std::string getName() const override;
    
private:
    // Membres (weights, bias, etc.)
    // Helpers privés
};

// Implementation: src/nn/layer_name.cpp
// - Constructeur: Initialiser poids
// - forward(): Calcul forward pass
// - backward(): Calcul backward pass
// - getName(): Retourner string
```

---

## 🚀 PROCHAINES ÉTAPES IMMÉDIATES

### ✅ Étapes Complétées:
1. ✅ **ReLU Layer** (30min) - DONE
2. ✅ **Linear Layer** (1-2h) - DONE
3. ✅ **Softmax** (1h) - DONE
4. ✅ **Flatten** (30min) - DONE

### 🔴 Prochaine Priorité (CRITICAL):

**Conv2D Layer** (4-6 heures)
- La plus complexe de toutes
- Cœur du CNN
- Nécessite convolution 2D implémentée correctement
- Backward pass complexe

```
Étapes Conv2D:
1. Initialiser kernels (outChannels x inChannels x H x W)
2. Forward: Convolution 2D avec padding et stride
3. Backward: Gradient computation for kernels and input
4. Tester avec des cas simples
5. Benchmark performance
```

### 📋 Après Conv2D:
1. **Sequential Model** (1-2h) - Orchestrate all layers
2. **MaxPool2D** (1-2h) - Pooling layer
3. **Loss Functions + Optimizer** (1-2h) - Cross-entropy + SGD
4. **Trainer + Data** (5-8h) - Full training pipeline
5. **Applications** (2-3h) - train/evaluate/predict apps

---

## 📞 NOTES FINALES

- **Code**: Suivre le style C++20 strict
- **Performance**: Release build toujours
- **Validation**: Tests rigoureux pour chaque feature
- **Documentation**: Commentaires clairs
- **Portabilité**: GCC/Clang/MSVC compatible

---

**Version**: 2.1  
**Date**: 2026-11-12 (Updated)
**Status**: Active Development  
**Last Update**: After implementing ReLU, Linear, Softmax, Flatten  
**Next Milestone**: Conv2D Layer Implementation  
**Estimated Timeline**: Conv2D = 4-6 hours | Full Mission 2 = 2-3 weeks

### 📊 Session Statistics:
- Layers Implemented: 4/7 (57%)
- Code Added: ~340 lines
- Tests Passing: 5/5 (100%)
- Build Status: ✅ Zero errors, zero warnings
- Overall Progress: ~14%

