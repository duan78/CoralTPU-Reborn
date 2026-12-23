# CoralTPU-Reborn NLP - Documentation de Déploiement

## Vue d'ensemble

Cette documentation décrit les étapes pour déployer le projet CoralTPU-Reborn NLP en production sur le Coral Edge TPU.

## Prérequis

### Matériel
- Coral Edge TPU USB Accelerator
- Carte Raspberry Pi ou système compatible
- Python 3.8+
- Bibliothèque Coral TPU installée

### Logiciel
- Ubuntu 20.04+ ou Raspberry Pi OS
- Python 3.8+
- pip et setuptools

## Installation

### 1. Installation des dépendances système

```bash
# Mettre à jour le système
sudo apt update && sudo apt upgrade -y

# Installer les dépendances de base
sudo apt install -y python3-pip python3-dev git curl wget

# Installer les dépendances du Coral TPU
echo "deb https://packages.cloud.google.com/apt coral-edgetpu-stable main" | sudo tee /etc/apt/sources.list.d/coral-edgetpu.list
curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo apt-key add -
sudo apt update
sudo apt install -y python3-tensorflow edgetpu-runtime
```

### 2. Installation du projet

```bash
# Cloner le dépôt
git clone https://github.com/duan78/CoralTPU-Reborn.git
cd CoralTPU-Reborn

# Installer les dépendances Python
pip install -r requirements.txt

# Installer le projet
pip install -e .
```

### 3. Vérification de l'installation

```bash
# Vérifier que le Coral TPU est détecté
python -c "from coral.device import Device; print(Device().info)"

# Tester les fonctionnalités NLP
python examples/nlp/embeddings_example.py
python examples/nlp/text_classifier_example.py
python examples/nlp/bm25_example.py
```

## Configuration

### 1. Configuration du Coral TPU

```python
from coral.device import Device

# Vérifier la disponibilité du TPU
device = Device()
print(f"TPU disponible: {device.is_available()}")
print(f"Informations: {device.info}")
```

### 2. Configuration des modèles

```python
from coral.nlp.embeddings.coral_embeddings import CoralEmbeddings, ModelType
from coral.nlp.classifiers.text_classifier import CoralTextClassifier, ModelType as ClassifierModelType

# Configurer les embeddings
embeddings = CoralEmbeddings(
    model_type=ModelType.SENTENCE_BERT,
    dimensions=384,
    normalize=True,
    clock="high"
)

# Configurer la classification
classifier = CoralTextClassifier(
    model_type=ClassifierModelType.DISTILBERT,
    labels=["positif", "négatif", "neutre"],
    clock="high"
)
```

## Déploiement en production

### 1. Service systemd

Créer un service systemd pour le projet :

```ini
[Unit]
Description=CoralTPU-Reborn NLP Service
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/CoralTPU-Reborn
Environment=PYTHONPATH=/home/pi/CoralTPU-Reborn
ExecStart=/usr/bin/python3 scripts/nlp_service.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

### 2. Script de service

Créer le script de service :

```python
#!/usr/bin/env python3
"""
Service NLP pour CoralTPU-Reborn
"""

import time
import logging
from coral.nlp.nlp_extension import CoralNLPExtension, NLPConfig

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """Fonction principale du service"""
    logger.info("Démarrage du service NLP CoralTPU-Reborn")
    
    # Initialiser l'extension NLP
    nlp_extension = CoralNLPExtension()
    
    # Boucle principale
    while True:
        try:
            # Traiter les requêtes
            text = "Le chat noir dort sur le tapis"
            result = nlp_extension.process_text(text)
            
            logger.info(f"Traitement terminé: {result}")
            
            # Attendre avant la prochaine itération
            time.sleep(1)
            
        except KeyboardInterrupt:
            logger.info("Arrêt du service demandé")
            break
        except Exception as e:
            logger.error(f"Erreur dans le service: {e}")
            time.sleep(5)

if __name__ == "__main__":
    main()
```

### 3. Activation du service

```bash
# Copier le service
sudo cp coraltpu-nlp.service /etc/systemd/system/

# Recharger systemd
sudo systemctl daemon-reload

# Activer le service
sudo systemctl enable coraltpu-nlp.service

# Démarrer le service
sudo systemctl start coraltpu-nlp.service

# Vérifier le statut
sudo systemctl status coraltpu-nlp.service
```

## Monitoring

### 1. Logs

```bash
# Voir les logs du service
sudo journalctl -u coraltpu-nlp.service -f

# Voir les logs d'erreur
sudo journalctl -u coraltpu-nlp.service -p err
```

### 2. Métriques

```python
from coral.nlp.benchmarking import CoralPerformanceMonitor

# Créer un moniteur de performance
monitor = CoralPerformanceMonitor()

# Mesurer les performances
monitor.start_measurement("embeddings_generation")
# ... code à mesurer ...
stats = monitor.end_measurement("embeddings_generation")
print(f"Statistiques: {stats}")
```

### 3. Alertes

```python
import smtplib
from email.mime.text import MIMEText

def send_alert(subject, message):
    """Envoie une alerte par email"""
    msg = MIMEText(message)
    msg['Subject'] = subject
    msg['From'] = 'coraltpu@example.com'
    msg['To'] = 'admin@example.com'
    
    with smtplib.SMTP('smtp.example.com', 587) as server:
        server.starttls()
        server.login('username', 'password')
        server.send_message(msg)

# Exemple d'utilisation
send_alert("Alerte CoralTPU", "Le service NLP a rencontré une erreur")
```

## Dépannage

### Problèmes courants

1. **Coral TPU non détecté**
   - Vérifier la connexion USB
   - Vérifier les permissions
   - Réinstaller le runtime Coral

2. **Performances lentes**
   - Vérifier le clock du TPU
   - Optimiser les dimensions des modèles
   - Utiliser le batch processing

3. **Mémoire insuffisante**
   - Réduire les dimensions des modèles
   - Utiliser la compression
   - Optimiser le pooling mémoire

### Solutions

```bash
# Vérifier les logs d'erreur
sudo journalctl -u coraltpu-nlp.service -p err

# Redémarrer le service
sudo systemctl restart coraltpu-nlp.service

# Vérifier l'utilisation mémoire
free -h

# Vérifier l'utilisation CPU
top -p $(pgrep -f coraltpu-nlp)
```

## Maintenance

### 1. Mises à jour

```bash
# Mettre à jour le projet
cd CoralTPU-Reborn
git pull origin main
pip install -r requirements.txt

# Redémarrer le service
sudo systemctl restart coraltpu-nlp.service
```

### 2. Sauvegarde

```bash
# Sauvegarder les données
tar -czf coraltpu-backup-$(date +%Y%m%d).tar.gz /home/pi/CoralTPU-Reborn

# Restaurer les données
tar -xzf coraltpu-backup-YYYYMMDD.tar.gz -C /
```

### 3. Surveillance

```bash
# Surveiller l'utilisation des ressources
htop

# Surveiller les logs
sudo journalctl -u coraltpu-nlp.service -f

# Surveiller la mémoire
watch -n 1 free -h
```

## Sécurité

### 1. Permissions

```bash
# Vérifier les permissions du service
ls -la /etc/systemd/system/coraltpu-nlp.service

# Vérifier les permissions des fichiers
ls -la /home/pi/CoralTPU-Reborn
```

### 2. Réseau

```bash
# Vérifier les ports ouverts
netstat -tlnp | grep coraltpu

# Configurer le pare-feu
sudo ufw allow 8080
```

### 3. Chiffrement

```bash
# Générer des clés SSH
ssh-keygen -t rsa -b 4096

# Configurer HTTPS
sudo apt install -y openssl
openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -days 365
```

## Performance

### Optimisations

1. **Utiliser le batch processing**
2. **Optimiser les dimensions des modèles**
3. **Utiliser la compression**
4. **Optimizer le pooling mémoire**
5. **Utiliser le clock "high" pour la performance**

### Benchmarks

```bash
# Exécuter les benchmarks
python scripts/nlp_benchmark.py

# Voir les résultats
cat benchmark_results.json
```

## Support

Pour le support, contactez :
- Email: support@example.com
- GitHub Issues: https://github.com/duan78/CoralTPU-Reborn/issues
- Documentation: https://coraltpu-reborn.readthedocs.io

## Licence

Ce projet est sous licence MIT. Voir le fichier LICENSE pour plus de détails.
