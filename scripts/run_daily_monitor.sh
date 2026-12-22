#!/bin/bash
# Script de monitorage quotidien du projet Coral TPU
# À configurer en cron pour exécution quotidienne

set -e

PROJECT_DIR="/home/mini/CoralTPU-Reborn"
LOG_FILE="$PROJECT_DIR/reports/daily_monitor.log"
TIMESTAMP=$(date '+%Y-%m-%d_%H-%M-%S')

echo "=== Monitorage Coral TPU - $TIMESTAMP ===" >> "$LOG_FILE"

# Se déplacer dans le projet
cd "$PROJECT_DIR"

# Exécuter le script Python de monitorage
python3 scripts/daily_coral_monitor.py 2>&1 | tee -a "$LOG_FILE"

echo "=== Monitorage terminé - $TIMESTAMP ===" >> "$LOG_FILE"
echo "" >> "$LOG_FILE"
