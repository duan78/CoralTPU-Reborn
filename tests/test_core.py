"""
Tests unitaires pour CoralTPU-Reborn

Ces tests vérifient les fonctionnalités clés sans nécessiter de clé Coral connectée.
"""
import unittest
import subprocess
import sys
import os
from pathlib import Path

# Ajouter le chemin du projet au PYTHONPATH
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class TestModuleImports(unittest.TestCase):
    """Tests d'importation des modules principaux"""
    
    def test_import_coral_reborn(self):
        """Vérifie que coral_reborn peut être importé"""
        import coral_reborn
        assert coral_reborn is not None
    
    def test_import_llm_reborn(self):
        """Vérifie que llm_reborn peut être importé"""
        import llm_reborn
        assert llm_reborn is not None
    
    def test_import_coral_package(self):
        """Vérifie que le package coral peut être importé"""
        import coral
        assert coral is not None
    
    def test_import_coral_runtime(self):
        """Vérifie que coral.runtime peut être importé"""
        from coral import runtime
        assert runtime is not None


class TestLLMConfiguration(unittest.TestCase):
    """Tests de configuration du LLM"""
    
    def test_tinylm_config(self):
        """Vérifie la configuration TinyLM"""
        from unittest.mock import patch
        from llm_reborn import TinyLM
        
        with patch.dict(os.environ, {"MOCKCORAL": "1"}):
            lm = TinyLM()
        assert lm.name == "stories15M"
        assert lm.cfg is not None
    
    def test_model_config(self):
        """Vérifie la configuration du modèle"""
        from unittest.mock import patch
        from llm_reborn import TinyLM
        
        with patch.dict(os.environ, {"MOCKCORAL": "1"}):
            lm = TinyLM()
        config = lm.cfg
        assert config["dim"] == 288
        assert config["hidden_dim"] == 768
        assert config["n_layers"] == 6
        assert config["n_heads"] == 6
        assert config["vocab_size"] == 32000


class TestFileStructure(unittest.TestCase):
    """Tests de structure de fichiers"""
    
    def test_main_files_exist(self):
        """Vérifie que les fichiers principaux existent"""
        main_files = [
            "coral_reborn.py",
            "llm_reborn.py",
            "boot_coral.py",
            "get_models.py",
            "setup.sh",
            "setup.cmd",
            "README.md",
            "README.fr.md",
            "TEST_REPORT.md",
        ]
        
        for file_name in main_files:
            file_path = PROJECT_ROOT / file_name
            assert file_path.exists(), f"File {file_name} not found"
    
    def test_docs_exist(self):
        """Vérifie que la documentation existe"""
        doc_files = [
            "docs/BENCHMARKS_UBUNTU.md",
            "docs/TEST_GUIDE_UBUNTU.md",
            "docs/results-linux.md",
            "docs/llm.md",
            "docs/llm.fr.md",
        ]
        
        for doc_file in doc_files:
            doc_path = PROJECT_ROOT / doc_file
            assert doc_path.exists(), f"Documentation {doc_file} not found"
    
    def test_bench_scripts_exist(self):
        """Vérifie que les scripts de benchmark existent"""
        bench_scripts = [
            "bench/llm_check.py",
            "bench/catalog.py",
            "bench/server_check.py",
            "bench/ssd_check.py",
        ]
        
        for script in bench_scripts:
            script_path = PROJECT_ROOT / script
            assert script_path.exists(), f"Script {script} not found"


class TestVersion(unittest.TestCase):
    """Tests de version"""
    
    def test_version_in_pyproject(self):
        """Vérifie que la version est définie et alignée entre pyproject.toml et coral/__init__.py"""
        pyproject_path = PROJECT_ROOT / "pyproject.toml"
        assert pyproject_path.exists()
        
        content = pyproject_path.read_text(encoding="utf-8")
        assert 'version = "0.5.0"' in content or "version = '0.5.0'" in content
        import coral
        assert coral.__version__ == "0.5.0"


class TestReadmeContent(unittest.TestCase):
    """Tests du contenu du README"""
    
    def test_readme_has_performance_metrics(self):
        """Vérifie que le README contient les métriques de performance"""
        readme_path = PROJECT_ROOT / "README.md"
        assert readme_path.exists()
        
        content = readme_path.read_text(encoding="utf-8")
        
        # Vérifier les métriques clés
        assert "517 tokens/s" in content or "517 tok/s" in content


class TestGitignore(unittest.TestCase):
    """Tests du .gitignore"""
    
    def test_gitignore_exists(self):
        """Vérifie que .gitignore existe"""
        gitignore_path = PROJECT_ROOT / ".gitignore"
        assert gitignore_path.exists()
    
    def test_tmp_in_gitignore(self):
        """Vérifie que tmp/ est dans .gitignore"""
        gitignore_path = PROJECT_ROOT / ".gitignore"
        content = gitignore_path.read_text()
        
        # Vérifier que tmp est ignoré
        assert "tmp/" in content or "tmp" in content


class TestResults(unittest.TestCase):
    """Tests des résultats de benchmark"""
    
    def test_results_directory_exists(self):
        """Vérifie que le dossier results/ existe"""
        results_dir = PROJECT_ROOT / "results"
        assert results_dir.exists()
    
    def test_linux_results_exist(self):
        """Vérifie que les résultats Linux existent"""
        linux_results = PROJECT_ROOT / "results" / "2026-12-18-linux"
        assert linux_results.exists()
    
    def test_llm_results_exist(self):
        """Vérifie que les résultats LLM existent"""
        llm_results_dir = PROJECT_ROOT / "results" / "2026-12-18-linux"
        if llm_results_dir.exists():
            # Vérifier qu'il y a des fichiers de résultats LLM
            llm_files = list(llm_results_dir.glob("llm_*.txt"))
            assert len(llm_files) > 0, "No LLM result files found"


class TestSetupScripts(unittest.TestCase):
    """Tests des scripts d'installation"""
    
    def test_setup_sh_exists(self):
        """Vérifie que setup.sh existe"""
        setup_sh = PROJECT_ROOT / "setup.sh"
        assert setup_sh.exists()
    
    def test_setup_sh_content(self):
        """Vérifie le contenu de setup.sh"""
        setup_sh = PROJECT_ROOT / "setup.sh"
        content = setup_sh.read_text()
        
        # Vérifier que le script contient les commandes importantes
        assert "python" in content
        assert "pip" in content or "venv" in content
    
    def test_setup_cmd_exists(self):
        """Vérifie que setup.cmd existe"""
        setup_cmd = PROJECT_ROOT / "setup.cmd"
        assert setup_cmd.exists()


class TestCoralConfig(unittest.TestCase):
    """Tests de configuration Coral"""
    
    def test_udev_rules_exist(self):
        """Vérifie que les règles udev existent"""
        udev_dir = PROJECT_ROOT / "udev"
        assert udev_dir.exists()
    
    def test_coral_service_exists(self):
        """Vérifie que le service coral existe"""
        udev_dir = PROJECT_ROOT / "udev"
        if udev_dir.exists():
            service_files = list(udev_dir.glob("*.service"))
            assert len(service_files) > 0, "No service files found"


if __name__ == "__main__":
    unittest.main(verbosity=2)
