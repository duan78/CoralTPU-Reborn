# Monitorage Quotidien Coral TPU

## Vue d'ensemble

Ce projet met en place un système de monitorage quotidien pour le projet CoralTPU-Reborn, permettant de :

1. **Tester automatiquement** les fonctionnalités du Coral TPU
2. **Vérifier l'état du matériel** (présence du stick USB)
3. **Surveiller les dépendances** Python
4. **Rechercher des améliorations** et ressources nouvelles
5. **Générer des rapports quotidiens**

## Scripts disponibles

### `scripts/daily_coral_monitor.py`
Script Python principal qui effectue toutes les vérifications.

**Fonctionnalités :**
- Exécution des tests pytest
- Vérification de la présence du Coral TPU via lsusb
- Vérification des dépendances Python
- Génération de rapports markdown

### `scripts/run_daily_monitor.sh`
Script shell wrapper pour exécution facile en cron.

## Configuration Cron

Pour configurer le monitorage quotidien, ajoutez cette ligne à votre crontab :

```bash
# Monitorage Coral TPU - tous les jours à 9h
0 9 * * * /home/mini/CoralTPU-Reborn/scripts/run_daily_monitor.sh
```

## Structure des rapports

Les rapports sont générés dans `reports/` avec le format :
- `daily_report_YYYY-MM-DD_HH-MM-SS.md` - Rapport quotidien complet
- `daily_monitor.log` - Log d'exécution

## Exemple de rapport

```markdown
# Rapport Quotidien Coral TPU - 2024-12-20

## État du projet

### Tests
- **Statut**: ✅ Succès
- **Détails**: Voir log ci-dessous

### Matériel
- **Coral TPU**: ✅ Détecté

### Dépendances
- **Statut**: ✅ Toutes installées

## Actions recommandées

- Vérifier les nouvelles ressources sur GitHub
- Tester les nouveaux modèles disponibles
```

## Extensions futures

### 1. Recherche Web Automatique
Intégrer des APIs de recherche pour trouver :
- Nouveaux projets Coral TPU sur GitHub
- Améliorations et optimisations
- Modèles pré-entraînés
- Tutoriels et guides

### 2. Tests de Performance
Ajouter des benchmarks automatiques :
- Latence d'inférence
- Throughput
- Consommation mémoire
- Comparaison avec CPU

### 3. Détection de Régressions
Mettre en place un système de comparaison avec les versions précédentes :
- Alertes sur régressions de performance
- Détection de nouveaux bugs
- Suivi des améliorations

### 4. Intégration CI/CD
Configurer GitHub Actions pour :
- Tests automatiques sur chaque push
- Vérification de compatibilité multi-plateforme
- Génération automatique de documentation

## Installation

1. **Cloner le projet** :
   ```bash
   git clone https://github.com/duan78/CoralTPU-Reborn.git
   cd CoralTPU-Reborn
   ```

2. **Installer les dépendances** :
   ```bash
   pip install -r requirements.txt
   ```

3. **Configurer le cron** :
   ```bash
   crontab -e
   # Ajouter la ligne de configuration ci-dessus
   ```

4. **Tester manuellement** :
   ```bash
   ./scripts/run_daily_monitor.sh
   ```

## Notes importantes

- Le monitorage nécessite que le Coral TPU soit branché pour les tests complets
- Les rapports sont stockés localement dans `reports/`
- Pour une intégration complète avec GitHub, configurez les webhooks

## Contribution

Les contributions sont les bienvenues ! N'hésitez pas à :
- Signaler des bugs
- Proposer des améliorations
- Ajouter de nouveaux tests
- Améliorer la documentation
