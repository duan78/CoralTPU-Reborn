# Script de lancement des tests continus en arrière-plan

#!/bin/bash
# Lance les tests continus du Coral TPU en arrière-plan avec rotation des logs

set -e

PROJECT_DIR="/home/mini/CoralTPU-Reborn"
LOG_DIR="$PROJECT_DIR/test_results"
PID_FILE="$LOG_DIR/continuous_tests.pid"
LOG_FILE="$LOG_DIR/continuous_tests.log"

# Créer le répertoire de logs si nécessaire
mkdir -p "$LOG_DIR"

# Fonction pour vérifier si le script est déjà en cours
is_running() {
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            return 0
        else
            # Le fichier PID existe mais le processus n'est plus actif
            rm -f "$PID_FILE"
            return 1
        fi
    else
        return 1
    fi
}

# Fonction pour arrêter les tests en cours
stop_tests() {
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        echo "Arrêt des tests continus (PID: $PID)..."
        kill "$PID" 2>/dev/null || true
        rm -f "$PID_FILE"
        echo "Tests arrêtés."
    else
        echo "Aucun test en cours."
    fi
}

# Fonction pour démarrer les tests
start_tests() {
    if is_running; then
        echo "Les tests continus sont déjà en cours (PID: $(cat $PID_FILE))"
        exit 1
    fi
    
    echo "Démarrage des tests continus du Coral TPU..."
    
    # Activer l'environnement virtuel si disponible
    if [ -f "$PROJECT_DIR/.venv/bin/activate" ]; then
        source "$PROJECT_DIR/.venv/bin/activate"
    fi
    
    # Lancer les tests en arrière-plan
    nohup python3 "$PROJECT_DIR/scripts/continuous_tests.py" > "$LOG_FILE" 2>&1 &
    PID=$!
    
    # Sauvegarder le PID
    echo "$PID" > "$PID_FILE"
    
    echo "Tests continus démarrés (PID: $PID)"
    echo "Logs: $LOG_FILE"
    echo "Pour arrêter: $0 stop"
}

# Fonction pour afficher le statut
status() {
    if is_running; then
        PID=$(cat "$PID_FILE")
        echo "✅ Tests continus en cours (PID: $PID)"
        
        # Afficher les dernières lignes du log
        if [ -f "$LOG_FILE" ]; then
            echo ""
            echo "Dernières lignes du log:"
            tail -10 "$LOG_FILE"
        fi
    else
        echo "❌ Tests continus non actifs"
        
        # Vérifier s'il y a des logs récents
        if [ -f "$LOG_FILE" ]; then
            echo ""
            echo "Dernier log disponible:"
            tail -5 "$LOG_FILE"
        fi
    fi
}

# Fonction pour afficher l'aide
usage() {
    echo "Usage: $0 {start|stop|status|restart}"
    echo ""
    echo "Commandes:"
    echo "  start   - Démarrer les tests continus en arrière-plan"
    echo "  stop    - Arrêter les tests continus"
    echo "  status  - Afficher le statut des tests"
    echo "  restart - Redémarrer les tests"
}

# Gestion des arguments
case "${1:-}" in
    start)
        start_tests
        ;;
    stop)
        stop_tests
        ;;
    status)
        status
        ;;
    restart)
        stop_tests
        sleep 2
        start_tests
        ;;
    *)
        usage
        exit 1
        ;;
esac
