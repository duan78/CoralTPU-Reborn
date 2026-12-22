#!/usr/bin/env python3
"""
Monitorage quotidien du projet Coral TPU
- Recherche de nouvelles ressources et améliorations
- Tests automatisés des fonctionnalités
- Détection de régressions
- Rapport quotidien
"""

import os
import sys
import json
import subprocess
import requests
from datetime import datetime, timedelta
from pathlib import Path

# Configuration
PROJECT_DIR = Path("/home/mini/CoralTPU-Reborn")
REPORTS_DIR = PROJECT_DIR / "reports"
LOG_FILE = REPORTS_DIR / "daily_monitor.log"

def setup_directories():
    """Crée les répertoires nécessaires"""
    REPORTS_DIR.mkdir(exist_ok=True)
    
def run_tests():
    """Exécute les tests du projet"""
    print("🧪 Exécution des tests...")
    result = subprocess.run(
        ["pytest", "tests/", "-v"],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True
    )
    
    if result.returncode == 0:
        print("✅ Tous les tests passent")
        return True, result.stdout
    else:
        print("❌ Échec des tests")
        return False, result.stderr

def check_hardware():
    """Vérifie la présence du Coral TPU"""
    print("🔍 Vérification du matériel...")
    
    # Vérifier lsusb
    result = subprocess.run(
        ["lsusb"],
        capture_output=True,
        text=True
    )
    
    if "18d1:9302" in result.stdout or "Google Inc." in result.stdout:
        print("✅ Coral TPU détecté")
        return True
    else:
        print("⚠️  Coral TPU non détecté")
        return False

def check_dependencies():
    """Vérifie les dépendances Python"""
    print("📦 Vérification des dépendances...")
    
    result = subprocess.run(
        ["pip", "list"],
        capture_output=True,
        text=True
    )
    
    required_deps = [
        "tensorflow",
        "numpy",
        "pillow",
        "opencv-python"
    ]
    
    missing = []
    for dep in required_deps:
        if dep not in result.stdout:
            missing.append(dep)
    
    if missing:
        print(f"⚠️  Dépendances manquantes: {', '.join(missing)}")
        return False, missing
    else:
        print("✅ Toutes les dépendances sont installées")
        return True, []

def search_research():
    """Recherche des ressources et améliorations"""
    print("🔍 Recherche de nouvelles ressources...")
    
    # Note: Web search n'est pas disponible dans cet environnement
    # On peut utiliser des requêtes HTTP directes ou d'autres APIs
    print("ℹ️  Recherche web non disponible - configuration manuelle requise")
    
    return {
        "status": "not_available",
        "message": "Web search non configuré"
    }

def generate_report(test_result, hardware_status, deps_status):
    """Génère un rapport quotidien"""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    report_file = REPORTS_DIR / f"daily_report_{timestamp}.md"
    
    report_content = f"""# Rapport Quotidien Coral TPU - {datetime.now().strftime('%Y-%m-%d')}

## État du projet

### Tests
- **Statut**: {'✅ Succès' if test_result[0] else '❌ Échec'}
- **Détails**: Voir log ci-dessous

### Matériel
- **Coral TPU**: {'✅ Détecté' if hardware_status else '⚠️  Non détecté'}

### Dépendances
- **Statut**: {'✅ Toutes installées' if deps_status[0] else '❌ Manquantes: ' + ', '.join(deps_status[1])}

## Actions recommandées

"""
    
    if not test_result[0]:
        report_content += "- 🔧 Corriger les tests en échec\n"
    
    if not hardware_status:
        report_content += "- 🔌 Vérifier la connexion USB du Coral TPU\n"
    
    if not deps_status[0]:
        report_content += f"- 📦 Installer les dépendances manquantes: {', '.join(deps_status[1])}\n"
    
    report_content += """
## Notes

- Ce rapport est généré automatiquement par le script de monitorage quotidien
- Pour plus de détails, consultez les logs dans `reports/daily_monitor.log`

---
*Généré le {}*
""".format(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    
    with open(report_file, 'w') as f:
        f.write(report_content)
    
    print(f"📄 Rapport généré: {report_file}")
    return report_file

def main():
    """Fonction principale"""
    print("🚀 Démarrage du monitorage quotidien Coral TPU")
    print("=" * 50)
    
    setup_directories()
    
    # Exécuter les vérifications
    test_result = run_tests()
    hardware_status = check_hardware()
    deps_status = check_dependencies()
    research_status = search_research()
    
    # Générer le rapport
    report_file = generate_report(test_result, hardware_status, deps_status)
    
    print("=" * 50)
    print("✅ Monitorage quotidien terminé")
    print(f"📄 Rapport: {report_file}")

if __name__ == "__main__":
    main()
